"""Shared aggregators, metrics, calibration, and backbone helpers for hltgeo."""
import os
import sys
import time
import json
import csv
import numpy as np
import torch
from scipy import stats

EPS = 1e-12

# Import upgraded_estimators from same directory
from .upgraded_estimators import (
    batched_wgeomedian,
    batched_flat_top,
    FlatTopGated,
    wgeomedian,
    flat_top_gate,
    cap_confidence,
    density_core_anchor,
    core_radius,
)

# ---------------------------------------------------------------------------
# Fast Batched PyTorch Implementations of ALL Baselines + Upgraded Estimators
# Input: X [B, N, 3], w [B, N], mask [B, N] (bool, optional) on CPU or CUDA
# Output: est [B, 3]
# ---------------------------------------------------------------------------

def batched_conf_mean(X, w, mask=None):
    if mask is not None:
        w = torch.where(mask, w, torch.zeros_like(w))
    sw = w.sum(dim=1, keepdim=True).clamp_min(EPS)
    return (w[..., None] * X).sum(dim=1) / sw


def batched_coord_median(X, w=None, mask=None):
    if mask is None:
        return torch.median(X, dim=1).values
    Xm = torch.where(mask[..., None], X, torch.full_like(X, float("nan")))
    return torch.nanmedian(Xm, dim=1).values


def batched_unweighted_gm(X, w=None, mask=None, it=40):
    B, N, _ = X.shape
    ones = torch.ones(B, N, device=X.device, dtype=X.dtype)
    if mask is not None:
        ones = torch.where(mask, ones, torch.zeros_like(ones))
    return batched_wgeomedian(X, ones, mask=mask, it=it)


def batched_wgm_native(X, w, mask=None, it=40):
    """Confidence-weighted geometric median (DUSt3R native L1 objective)."""
    return batched_wgeomedian(X, w, mask=mask, it=it)


def batched_huber(X, w=None, mask=None, delta=1.345, it=30):
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m = batched_unweighted_gm(X, mask=mask, it=20)
    d = torch.linalg.norm(X - m[:, None, :], dim=2)
    dm = torch.where(mask, d, torch.full_like(d, float("nan")))
    s = (torch.nanmedian(dm, dim=1).values * 1.4826).clamp_min(1e-6)
    for _ in range(it):
        r = torch.linalg.norm(X - m[:, None, :], dim=2)
        thr = delta * s[:, None]
        wt = torch.where(r <= thr, torch.ones_like(r), thr / r.clamp_min(EPS))
        wt = torch.where(mask, wt, torch.zeros_like(wt))
        sw = wt.sum(dim=1, keepdim=True).clamp_min(EPS)
        m = (wt[..., None] * X).sum(dim=1) / sw
    return m


def batched_ransac(X, w=None, mask=None, n_hyp=16):
    """Batched 3D consensus RANSAC using point hypotheses and MAD scale."""
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m0 = batched_unweighted_gm(X, mask=mask, it=15)
    d0 = torch.linalg.norm(X - m0[:, None, :], dim=2)
    dm = torch.where(mask, d0, torch.full_like(d0, float("nan")))
    thr = (2.5 * torch.nanmedian(dm, dim=1).values).clamp_min(1e-4)  # [B]
    # Pairwise distances [B, N, N]
    K = min(N, n_hyp)
    # Pick up to K valid hypotheses (first K indices)
    H = X[:, :K, :]  # [B, K, 3]
    # dists: [B, K, N]
    dists = torch.linalg.norm(H[:, :, None, :] - X[:, None, :, :], dim=-1)
    inliers = (dists <= thr[:, None, None]) & mask[:, None, :]  # [B, K, N]
    # Mask out invalid hypotheses
    h_valid = mask[:, :K]  # [B, K]
    counts = inliers.sum(dim=2).to(X.dtype) * h_valid.to(X.dtype)  # [B, K]
    best_k = counts.argmax(dim=1)  # [B]
    best_mask = inliers[torch.arange(B, device=X.device), best_k]  # [B, N]
    has_any = best_mask.any(dim=1, keepdim=True)
    bm_f = best_mask.to(X.dtype)
    est = (bm_f[..., None] * X).sum(dim=1) / bm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    return torch.where(has_any, est, m0)


def batched_gwgm_orig(X, w, mask=None, beta=1.5):
    """Original GWGM: unweighted GM anchor, MAD scale, uncapped exponential gate, WGM."""
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m0 = batched_unweighted_gm(X, mask=mask, it=30)
    d = torch.linalg.norm(X - m0[:, None, :], dim=2)
    dm = torch.where(mask, d, torch.full_like(d, float("nan")))
    s = torch.nanmedian(dm, dim=1).values.clamp_min(1e-12)
    wt = w * torch.exp(-beta * d / s[:, None])
    wt = torch.where(mask, wt, torch.zeros_like(wt))
    return batched_wgeomedian(X, wt, mask=mask, init=m0, it=30)


def batched_cgm_orig(X, w, mask=None, beta=1.5, q=0.5):
    """Original CGM: density-core radius scale, uncapped exponential gate, WGM."""
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m0 = batched_unweighted_gm(X, mask=mask, it=30)
    # Pairwise distances [B, N, N]
    dists = torch.linalg.norm(X[:, :, None, :] - X[:, None, :, :], dim=-1)
    # Fill invalid with +inf
    inv = ~mask
    dists = dists.masked_fill(inv[:, None, :] | inv[:, :, None], float("inf"))
    n_valid = mask.sum(dim=1).clamp_min(1)  # [B]
    k = torch.clamp((n_valid.float() * q).ceil().long(), min=1, max=N)
    sorted_d, _ = torch.sort(dists, dim=2)  # [B, N, N]
    # k-th neighbor radius for each point i
    idx = (k - 1).view(B, 1, 1).expand(B, N, 1)
    r_k = torch.gather(sorted_d, 2, idx).squeeze(2)  # [B, N]
    r_k = r_k.masked_fill(inv, float("inf"))
    best_i = r_k.argmin(dim=1)  # [B]
    r_core = r_k[torch.arange(B, device=X.device), best_i].clamp_min(1e-12)
    # Also fallback if inf
    d = torch.linalg.norm(X - m0[:, None, :], dim=2)
    dm = torch.where(mask, d, torch.full_like(d, float("nan")))
    s_med = torch.nanmedian(dm, dim=1).values.clamp_min(1e-12)
    s = torch.where(torch.isfinite(r_core) & (r_core > 1e-12), r_core, s_med)
    wt = w * torch.exp(-beta * d / s[:, None])
    wt = torch.where(mask, wt, torch.zeros_like(wt))
    return batched_wgeomedian(X, wt, mask=mask, init=m0, it=30)


def batched_core_flat_top(X, w, mask=None, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean"):
    """Upgraded Core-FT: density-core anchor (if majority support) + capped conf + flat-top Tukey gate."""
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m_gm = batched_unweighted_gm(X, mask=mask, it=30)
    # Density-core anchor
    dists = torch.linalg.norm(X[:, :, None, :] - X[:, None, :, :], dim=-1)
    inv = ~mask
    dists = dists.masked_fill(inv[:, None, :] | inv[:, :, None], float("inf"))
    n_valid = mask.sum(dim=1).clamp_min(1)
    k = torch.clamp((n_valid.float() * 0.5).ceil().long(), min=1, max=N)
    sorted_d, _ = torch.sort(dists, dim=2)
    idx = (k - 1).view(B, 1, 1).expand(B, N, 1)
    r_k = torch.gather(sorted_d, 2, idx).squeeze(2).masked_fill(inv, float("inf"))
    best_i = r_k.argmin(dim=1)
    a_core = X[torch.arange(B, device=X.device), best_i]
    r_core = r_k[torch.arange(B, device=X.device), best_i].clamp_min(1e-12)
    sup_core = ((torch.linalg.norm(X - a_core[:, None, :], dim=2) <= 1.5 * r_core[:, None]) & mask).sum(1).float() / n_valid.float()
    sup_gm = ((torch.linalg.norm(X - m_gm[:, None, :], dim=2) <= 1.5 * r_core[:, None]) & mask).sum(1).float() / n_valid.float()
    use_core = (n_valid >= 4) & torch.isfinite(r_core) & (sup_core >= 0.5) & (sup_core >= sup_gm)
    anchor = torch.where(use_core[:, None], a_core, m_gm)

    d = torch.linalg.norm(X - anchor[:, None, :], dim=2)
    dm = torch.where(mask, d, torch.full_like(d, float("nan")))
    s = torch.nanmedian(dm, dim=1).values.clamp_min(1e-12)
    wm = torch.where(mask, w, torch.full_like(w, float("nan")))
    wmed = torch.nanmedian(wm, dim=1).values
    wbar = torch.minimum(w, cap * wmed[:, None]) if cap is not None else w

    u = d / s[:, None]
    t = ((tau2 ** 2 - u ** 2) / (tau2 ** 2 - tau1 ** 2)).clamp(0.0, 1.0)
    g = torch.where(u <= tau1, torch.ones_like(u), t ** 2)
    g = torch.where(u >= tau2, torch.zeros_like(g), g)
    wt = torch.where(mask, wbar * g, torch.zeros_like(g))
    if fusion == "wgm":
        return batched_wgeomedian(X, wt, mask=mask & (wt > 0), init=anchor, it=30)
    sw = wt.sum(dim=1, keepdim=True)
    est = (wt[..., None] * X).sum(dim=1) / sw.clamp_min(EPS)
    return torch.where(sw > 0, est, anchor)


def batched_aniso_flat_top(X, w, mask=None, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean", ridge=0.1):
    """SO(3)-equivariant Mahalanobis-whitened flat-top gated estimator (batched PyTorch)."""
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m0 = batched_unweighted_gm(X, mask=mask, it=30)
    diff = X - m0[:, None, :]  # [B, N, 3]
    r0 = torch.linalg.norm(diff, dim=2)
    r0m = torch.where(mask, r0, torch.full_like(r0, float("nan")))
    s = torch.nanmedian(r0m, dim=1).values.clamp_min(1e-12)

    # Core mask for robust covariance
    core = (r0 <= tau2 * s[:, None]) & mask
    core_cnt = core.sum(dim=1)
    fallback = (r0 <= s[:, None] * 1.01) & mask
    core = torch.where((core_cnt >= 4)[:, None], core, fallback)
    core_f = core.to(X.dtype)
    cnt = core_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_c = (core_f[..., None] * X).sum(dim=1) / cnt
    Z = (X - mean_c[:, None, :]) * core_f[..., None]  # [B, N, 3]
    C = torch.einsum("bni,bnj->bij", Z, Z) / (cnt[..., None] - 1.0).clamp_min(1.0)
    # Isotropic ridge shrinkage preserves SO(3) equivariance
    eye = torch.eye(3, device=X.device, dtype=X.dtype).unsqueeze(0)
    iso = (C[:, 0, 0] + C[:, 1, 1] + C[:, 2, 2]) / 3.0  # [B]
    C = (1.0 - ridge) * C + ridge * iso[:, None, None] * eye
    # Floor eigenvalues
    ev, V = torch.linalg.eigh(C)
    ev_floor = (1e-5 * ev.max(dim=1, keepdim=True).values.clamp_min(1e-12))
    ev = torch.maximum(ev, ev_floor)
    # Inverse covariance Ci = V diag(1/ev) V^T
    Ci = torch.einsum("bik,bk,bjk->bij", V, 1.0 / ev, V)
    dm = torch.sqrt(torch.einsum("bni,bij,bnj->bn", diff, Ci, diff).clamp_min(0.0))
    dmm = torch.where(mask, dm, torch.full_like(dm, float("nan")))
    med_m = torch.nanmedian(dmm, dim=1).values.clamp_min(1e-12)
    u = dm * (s / med_m)[:, None] / s[:, None]  # == dm / med_m

    # Use Euclidean u if too few points
    use_mahal = (mask.sum(dim=1) >= 5) & torch.isfinite(med_m)
    u = torch.where(use_mahal[:, None], u, r0 / s[:, None])

    wm = torch.where(mask, w, torch.full_like(w, float("nan")))
    wmed = torch.nanmedian(wm, dim=1).values
    wbar = torch.minimum(w, cap * wmed[:, None]) if cap is not None else w

    t = ((tau2 ** 2 - u ** 2) / (tau2 ** 2 - tau1 ** 2)).clamp(0.0, 1.0)
    g = torch.where(u <= tau1, torch.ones_like(u), t ** 2)
    g = torch.where(u >= tau2, torch.zeros_like(g), g)
    wt = torch.where(mask, wbar * g, torch.zeros_like(g))
    if fusion == "wgm":
        return batched_wgeomedian(X, wt, mask=mask & (wt > 0), init=m0, it=30)
    sw = wt.sum(dim=1, keepdim=True)
    est = (wt[..., None] * X).sum(dim=1) / sw.clamp_min(EPS)
    return torch.where(sw > 0, est, m0)


def batched_ft_diagnostics(X, w, mask=None, tau1=2.0, tau2=3.5, cap=3.0):
    """Return full diagnostic signals for interpretability:
       est_wgm, est_mean, m0, scale_s, gate_g [B,N], suppression [B,N]=1-g,
       miscal_attr [B,N] = normalized_conf * (1-g), residuals [B,N].
    """
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m0 = batched_unweighted_gm(X, mask=mask, it=30)
    d = torch.linalg.norm(X - m0[:, None, :], dim=2)
    dm = torch.where(mask, d, torch.full_like(d, float("nan")))
    s = torch.nanmedian(dm, dim=1).values.clamp_min(1e-12)
    wm = torch.where(mask, w, torch.full_like(w, float("nan")))
    wmed = torch.nanmedian(wm, dim=1).values.clamp_min(1e-12)
    wbar = torch.minimum(w, cap * wmed[:, None])
    u = d / s[:, None]
    t = ((tau2 ** 2 - u ** 2) / (tau2 ** 2 - tau1 ** 2)).clamp(0.0, 1.0)
    g = torch.where(u <= tau1, torch.ones_like(u), t ** 2)
    g = torch.where(u >= tau2, torch.zeros_like(g), g)
    g = torch.where(mask, g, torch.zeros_like(g))
    wt = torch.where(mask, wbar * g, torch.zeros_like(g))
    sw = wt.sum(dim=1, keepdim=True)
    est_mean = torch.where(sw > 0, (wt[..., None] * X).sum(dim=1) / sw.clamp_min(EPS), m0)
    est_wgm = batched_wgeomedian(X, wt, mask=mask & (wt > 0), init=m0, it=30)
    suppression = torch.where(mask, 1.0 - g, torch.zeros_like(g))
    # Overconfidence attribution: high raw confidence relative to median AND strongly suppressed
    rel_conf = (w / wmed[:, None]).clamp(0.0, 20.0)
    miscal_attr = rel_conf * suppression
    return {
        "est_wgm": est_wgm,
        "est_mean": est_mean,
        "anchor": m0,
        "scale_s": s,
        "gate_g": g,
        "suppression": suppression,
        "miscal_attr": miscal_attr,
        "residuals": d,
        "u": u,
    }


METHOD_NAMES = [
    "conf_mean",
    "wgm",
    "unweighted_gm",
    "coord_median",
    "huber",
    "ransac",
    "gwgm_orig",
    "cgm_orig",
    "tc_gwgm",
    "ft_mean",
    "core_ft_mean",
    "aniso_ft_wgm",
    "aniso_ft_mean",
]


def run_all_methods_batched(X_np, w_np, mask_np=None, device="cuda", chunk=4096):
    """Run all 13 aggregators in chunks on GPU/CPU.
    X_np: [M, N, 3], w_np: [M, N], mask_np: [M, N] bool (or None).
    Returns dict[method_name -> np.ndarray [M, 3]].
    """
    M = X_np.shape[0]
    out = {m: np.zeros((M, 3), dtype=np.float64) for m in METHOD_NAMES}
    if M == 0:
        return out
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    with torch.no_grad():
        for start in range(0, M, chunk):
            end = min(M, start + chunk)
            X = torch.as_tensor(X_np[start:end], dtype=torch.float32, device=dev)
            w = torch.as_tensor(w_np[start:end], dtype=torch.float32, device=dev).clamp_min(1e-8)
            msk = None if mask_np is None else torch.as_tensor(mask_np[start:end], dtype=torch.bool, device=dev)
            res = {
                "conf_mean": batched_conf_mean(X, w, msk),
                "wgm": batched_wgm_native(X, w, msk),
                "unweighted_gm": batched_unweighted_gm(X, w, msk),
                "coord_median": batched_coord_median(X, w, msk),
                "huber": batched_huber(X, w, msk),
                "ransac": batched_ransac(X, w, msk),
                "gwgm_orig": batched_gwgm_orig(X, w, msk),
                "cgm_orig": batched_cgm_orig(X, w, msk),
                "tc_gwgm": batched_flat_top(X, w, msk, tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm"),
                "ft_mean": batched_flat_top(X, w, msk, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean"),
                "core_ft_mean": batched_core_flat_top(X, w, msk, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean"),
                "aniso_ft_wgm": batched_aniso_flat_top(X, w, msk, tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm"),
                "aniso_ft_mean": batched_aniso_flat_top(X, w, msk, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean"),
            }
            for k, v in res.items():
                out[k][start:end] = v.detach().cpu().numpy().astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# Metrics, Statistical Significance, and Confidence Calibration
# ---------------------------------------------------------------------------

def compute_metrics(errs, thr1=0.25, thr2=0.50):
    e = np.asarray(errs, dtype=np.float64)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {"n": 0}
    return {
        "n": int(len(e)),
        "median": float(np.median(e)),
        "mean": float(np.mean(e)),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "p90": float(np.percentile(e, 90)),
        "p95": float(np.percentile(e, 95)),
        f"gor_{thr1}": float(np.mean(e > thr1)),
        f"gor_{thr2}": float(np.mean(e > thr2)),
    }


def paired_significance(errs_ours, errs_base, n_boot=500, seed=42):
    a = np.asarray(errs_ours, dtype=np.float64)
    b = np.asarray(errs_base, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if len(a) < 10:
        return {"n": int(len(a)), "wilcoxon_p": None}
    diff = a - b  # negative means ours is better (lower error)
    try:
        # Subsample to at most 20000 for speed if huge
        if len(diff) > 20000:
            rng0 = np.random.RandomState(seed)
            idx = rng0.choice(len(diff), 20000, replace=False)
            d_sub = diff[idx]
        else:
            d_sub = diff
        nz = d_sub[np.abs(d_sub) > 1e-12]
        p_val = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 10 else 1.0
    except Exception:
        p_val = None
    rng = np.random.RandomState(seed)
    n = len(a)
    idx_mat = rng.randint(0, n, size=(n_boot, min(n, 5000)))
    med_diffs = np.median(a[idx_mat], axis=1) - np.median(b[idx_mat], axis=1)
    mean_diffs = np.mean(a[idx_mat], axis=1) - np.mean(b[idx_mat], axis=1)
    return {
        "n": int(n),
        "win_rate": float(np.mean(a < b)),
        "median_diff": float(np.median(a) - np.median(b)),
        "median_diff_ci95": [float(np.percentile(med_diffs, 2.5)), float(np.percentile(med_diffs, 97.5))],
        "mean_diff": float(np.mean(a) - np.mean(b)),
        "mean_diff_ci95": [float(np.percentile(mean_diffs, 2.5)), float(np.percentile(mean_diffs, 97.5))],
        "wilcoxon_p": p_val,
    }


def confidence_calibration(confs, errs, thr1=0.25, thr2=0.50, n_bins=10):
    c = np.asarray(confs, dtype=np.float64)
    e = np.asarray(errs, dtype=np.float64)
    valid = np.isfinite(c) & np.isfinite(e) & (c > 0)
    c, e = c[valid], e[valid]
    if len(c) < 20:
        return {"n": int(len(c))}
    rho_s, p_s = stats.spearmanr(c, e)
    r_p, _ = stats.pearsonr(np.log1p(c), np.log1p(e))
    # Quantile bins for reliability curve
    qs = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(c, qs)
    bins = []
    # Also compute ECE for "inlier" probability proxy: rank-normalized confidence vs P(err <= thr1)
    c_rank = stats.rankdata(c) / float(len(c))
    is_inlier = (e <= thr1).astype(np.float64)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (c >= lo) & (c <= hi if i == n_bins - 1 else c < hi)
        if m.sum() == 0:
            continue
        emp_acc = float(np.mean(is_inlier[m]))
        avg_rank_conf = float(np.mean(c_rank[m]))
        ece += (m.sum() / float(len(c))) * abs(emp_acc - avg_rank_conf)
        bins.append({
            "bin": i,
            "n": int(m.sum()),
            "conf_lo": float(lo),
            "conf_hi": float(hi),
            "conf_mean": float(np.mean(c[m])),
            "err_median": float(np.median(e[m])),
            "err_mean": float(np.mean(e[m])),
            "err_p90": float(np.percentile(e[m], 90)),
            "gross_rate_thr1": float(np.mean(e[m] > thr1)),
            "gross_rate_thr2": float(np.mean(e[m] > thr2)),
        })
    top20 = c >= np.percentile(c, 80)
    top10 = c >= np.percentile(c, 90)
    return {
        "n": int(len(c)),
        "spearman_conf_err": float(rho_s),
        "spearman_p": float(p_s),
        "pearson_log_conf_err": float(r_p),
        "rank_ece": float(ece),
        "overall_gross_thr1": float(np.mean(e > thr1)),
        "overall_gross_thr2": float(np.mean(e > thr2)),
        "top20_conf_gross_thr1": float(np.mean(e[top20] > thr1)),
        "top20_conf_gross_thr2": float(np.mean(e[top20] > thr2)),
        "top10_conf_gross_thr1": float(np.mean(e[top10] > thr1)),
        "top10_conf_gross_thr2": float(np.mean(e[top10] > thr2)),
        "bins": bins,
    }


def apply_contamination(X_np, w_np, mask_np, regime="clean", seed=0):
    """Apply standardized contamination regimes to candidate sets [M, N, 3], [M, N]."""
    X = X_np.copy()
    w = w_np.copy()
    if regime == "clean":
        return X, w
    rng = np.random.RandomState(seed)
    M, N, _ = X.shape
    for i in range(M):
        valid_idx = np.where(mask_np[i])[0]
        nv = len(valid_idx)
        if nv < 4:
            continue
        if regime == "realistic_lowconf":
            k = max(1, int(round(0.20 * nv)))
            chosen = rng.choice(valid_idx, k, replace=False)
            dirs = rng.randn(k, 3)
            dirs /= (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12)
            X[i, chosen] += dirs * rng.uniform(0.5, 2.0, size=(k, 1))
            w[i, chosen] = np.median(w[i, valid_idx]) * rng.uniform(0.05, 0.25, size=k)
        elif regime in ("adv_20", "adv_40", "adv_unbounded_1e6"):
            eps = 0.20 if regime == "adv_20" else (0.40 if regime == "adv_40" else 0.20)
            k = max(1, min(int(np.floor(eps * nv)), (nv - 1) // 2))
            if k < 1:
                continue
            chosen = rng.choice(valid_idx, k, replace=False)
            # Coherent off-axis outlier cluster (worst case)
            d_dir = rng.randn(3)
            d_dir /= (np.linalg.norm(d_dir) + 1e-12)
            dist = 2.0 if regime != "adv_unbounded_1e6" else 5.0
            X[i, chosen] = np.median(X[i, valid_idx], axis=0) + d_dir * dist + rng.randn(k, 3) * 0.02
            w_med = np.median(w[i, valid_idx])
            mult = 5.0 if regime != "adv_unbounded_1e6" else 1e6
            w[i, chosen] = w_med * mult
        else:
            raise ValueError(f"Unknown regime: {regime}")
    return X, w


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_summary_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
