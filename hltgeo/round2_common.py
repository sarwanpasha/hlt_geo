"""round2_common.py -- Round 2 helpers for the revision experiments.

Batched GPU implementation of the strict 50%-core anisotropic (MCD-style) gated estimators
introduced in run_job6b_theory_fix.py (StrictCoreAnisoGated), plus diagnostics
(strict-core covariance, Mahalanobis radii, gate values) and large-font plotting defaults.

StrictCoreAnisoGated (job6b), reproduced exactly:
  m0   = unweighted geometric median
  s    = median_i ||x_i - m0||
  core = the k = max(4, ceil(0.5 N)) points closest to m0   (strict 50% core)
  C    = cov(core) centred at the core's geometric median, shrunk 10% to isotropy, eig-floored
  dM_i = sqrt( (x_i - m0)^T C^{-1} (x_i - m0) )
  u_i  = dM_i / median_j dM_j
  g    = Tukey/flat-top gate(u; tau1, tau2);  wbar = min(w, cap * median(w));  wt = wbar * g
  fusion = weighted geometric median (wgm) or weighted mean (mean)
"""
import os
import numpy as np
import torch

from . import exp_common as EC
from .exp_common import (
    batched_unweighted_gm, batched_wgeomedian, batched_conf_mean, batched_coord_median,
    batched_huber, batched_ransac, batched_gwgm_orig, batched_cgm_orig, batched_flat_top,
    batched_core_flat_top, run_all_methods_batched, compute_metrics, apply_contamination,
    save_json, save_summary_csv,
)
from .upgraded_estimators import batched_wgeomedian as _bwgm  # noqa

EPS = 1e-12


def _nanmed(v, mask):
    """Median over valid entries, matching numpy.median (average of the two middle values for even counts).
    torch.nanmedian returns the lower middle value, which differs from the job6b numpy code for even N."""
    vm = torch.where(mask, v, torch.full_like(v, float("inf")))
    srt, _ = torch.sort(vm, dim=1)
    n = mask.sum(dim=1).clamp_min(1)
    lo = torch.gather(srt, 1, ((n - 1) // 2)[:, None]).squeeze(1)
    hi = torch.gather(srt, 1, (n // 2)[:, None]).squeeze(1)
    return 0.5 * (lo + hi)


def strict_core_aniso_diag(X, w, mask=None, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1):
    """Return dict with estimate and diagnostics for the strict 50%-core anisotropic estimator."""
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m0 = batched_unweighted_gm(X, mask=mask, it=100)
    d = X - m0[:, None, :]
    r0 = torch.linalg.norm(d, dim=2)
    s = _nanmed(r0, mask).clamp_min(1e-12)
    n_valid = mask.sum(dim=1)
    k = torch.clamp(torch.ceil(0.5 * n_valid.float()).long(), min=4)
    k = torch.minimum(k, n_valid.clamp_min(1))
    r0_inf = torch.where(mask, r0, torch.full_like(r0, float("inf")))
    order = torch.argsort(r0_inf, dim=1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(N, device=X.device).expand(B, N))
    core = (rank < k[:, None]) & mask

    # centre = geometric median of the core
    c_core = batched_wgeomedian(X, core.to(X.dtype), mask=core, it=60)
    Z = (X - c_core[:, None, :]) * core[..., None].to(X.dtype)
    cnt = core.sum(dim=1).to(X.dtype)
    C = torch.einsum("bni,bnj->bij", Z, Z) / (cnt - 1.0).clamp_min(1.0)[:, None, None]
    eye = torch.eye(3, device=X.device, dtype=X.dtype)[None]
    iso = torch.diagonal(C, dim1=1, dim2=2).sum(1) / 3.0
    C = (1.0 - ridge) * C + ridge * iso[:, None, None] * eye
    ev, V = torch.linalg.eigh(C)
    ev = torch.maximum(ev, 1e-6 * ev.max(dim=1, keepdim=True).values.clamp_min(EPS))
    C = torch.einsum("bik,bk,bjk->bij", V, ev, V)
    Ci = torch.einsum("bik,bk,bjk->bij", V, 1.0 / ev, V)
    dm = torch.sqrt(torch.einsum("bni,bij,bnj->bn", d, Ci, d).clamp_min(0.0))
    med_m = _nanmed(dm, mask).clamp_min(1e-12)
    u_m = dm / med_m[:, None]
    u_e = r0 / s[:, None]
    use_m = (n_valid >= 5)[:, None]
    u = torch.where(use_m, u_m, u_e)

    t = ((tau2 ** 2 - u ** 2) / (tau2 ** 2 - tau1 ** 2)).clamp(0.0, 1.0)
    g = torch.where(u <= tau1, torch.ones_like(u), t ** 2)
    g = torch.where(u >= tau2, torch.zeros_like(g), g)
    g = torch.where(mask, g, torch.zeros_like(g))
    wmed = _nanmed(w, mask)
    wbar = torch.minimum(w, cap * wmed[:, None]) if cap is not None else w
    wt = torch.where(mask, wbar * g, torch.zeros_like(g))
    if fusion == "wgm":
        est = batched_wgeomedian(X, wt, mask=mask & (wt > 0), init=m0, it=100)
        no_w = wt.sum(1) <= EPS
        est = torch.where(no_w[:, None], m0, est)
    else:
        sw = wt.sum(dim=1, keepdim=True)
        est = torch.where(sw > 0, (wt[..., None] * X).sum(dim=1) / sw.clamp_min(EPS), m0)

    # eigen decomposition ascending: ev[:,0] <= ev[:,1] <= ev[:,2]; principal axis = largest
    lam1 = ev[:, 2]
    lam2 = ev[:, 1]
    v1 = V[:, :, 2]
    det_c = (ev[:, 0] * ev[:, 1] * ev[:, 2]).clamp_min(0.0)
    dm_masked_max = torch.where(mask, dm, torch.full_like(dm, -float("inf"))).max(dim=1).values
    jump = dm_masked_max / _nanmed(dm, mask).clamp_min(1e-12)
    return {
        "est": est, "anchor": m0, "scale_s": s, "gate_g": g, "u": u, "dM": dm,
        "cov": C, "eigvals": ev, "v1": v1, "lam1_over_lam2": lam1 / lam2.clamp_min(EPS),
        "lam1_over_trace": lam1 / ev.sum(1).clamp_min(EPS),
        "aniso_volume": det_c ** (1.0 / 6.0), "jump_ratio": jump, "core": core,
        "supp_rate": (torch.where(mask, 1.0 - g, torch.zeros_like(g)).sum(1) / n_valid.clamp_min(1).to(X.dtype)),
    }


NEW_METHODS = {
    "aniso_mcd_tukey_wgm": dict(tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm"),
    "aniso_mcd_tukey_mean": dict(tau1=0.0, tau2=3.5, cap=2.0, fusion="mean"),
    "aniso_mcd_ft_wgm": dict(tau1=1.0, tau2=3.5, cap=2.0, fusion="wgm"),
    "aniso_mcd_ft_mean": dict(tau1=1.0, tau2=3.5, cap=2.0, fusion="mean"),
}

BASELINES = ["conf_mean", "wgm", "coord_median", "huber", "ransac", "gwgm_orig", "cgm_orig", "tc_gwgm", "core_ft_mean"]
JOB7_METHODS = BASELINES + list(NEW_METHODS.keys())


def run_methods(X_np, w_np, mask_np=None, methods=None, device="cuda", chunk=4096, extra_base=()):
    """Run requested methods. Baselines come from exp_common.run_all_methods_batched (identical to jobs 1-5)."""
    methods = list(methods or JOB7_METHODS)
    M = X_np.shape[0]
    out = {m: np.zeros((M, 3), dtype=np.float64) for m in methods}
    if M == 0:
        return out
    base_needed = [m for m in methods if m not in NEW_METHODS]
    if base_needed:
        allb = run_all_methods_batched(X_np, w_np, mask_np, device=device, chunk=chunk)
        for m in base_needed:
            out[m] = allb[m]
    new_needed = [m for m in methods if m in NEW_METHODS]
    if new_needed:
        dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        with torch.no_grad():
            for st in range(0, M, chunk):
                en = min(M, st + chunk)
                X = torch.as_tensor(X_np[st:en], dtype=torch.float32, device=dev)
                w = torch.as_tensor(w_np[st:en], dtype=torch.float32, device=dev).clamp_min(1e-8)
                msk = None if mask_np is None else torch.as_tensor(mask_np[st:en], dtype=torch.bool, device=dev)
                for m in new_needed:
                    r = strict_core_aniso_diag(X, w, msk, **NEW_METHODS[m])
                    out[m][st:en] = r["est"].cpu().numpy().astype(np.float64)
    return out


def diag_numpy(X_np, w_np, mask_np=None, device="cuda", chunk=8192, **kw):
    """Diagnostics of the strict-core anisotropic estimator (default Tukey tau1=0, cap=2) as numpy arrays."""
    M, N, _ = X_np.shape
    keys_m = ["scale_s", "supp_rate", "jump_ratio", "aniso_volume", "lam1_over_lam2", "lam1_over_trace"]
    res = {k: np.zeros(M) for k in keys_m}
    res["gate_g"] = np.zeros((M, N))
    res["dM"] = np.zeros((M, N))
    res["v1"] = np.zeros((M, 3))
    res["anchor"] = np.zeros((M, 3))
    res["est"] = np.zeros((M, 3))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    with torch.no_grad():
        for st in range(0, M, chunk):
            en = min(M, st + chunk)
            X = torch.as_tensor(X_np[st:en], dtype=torch.float32, device=dev)
            w = torch.as_tensor(w_np[st:en], dtype=torch.float32, device=dev).clamp_min(1e-8)
            msk = None if mask_np is None else torch.as_tensor(mask_np[st:en], dtype=torch.bool, device=dev)
            r = strict_core_aniso_diag(X, w, msk, **kw)
            for k in keys_m + ["gate_g", "dM", "v1", "anchor", "est"]:
                res[k][st:en] = r[k].cpu().numpy()
    return res


def set_large_fonts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.titleweight": "bold",
        "axes.labelsize": 16,
        "axes.labelweight": "bold",
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 13.5,
        "legend.title_fontsize": 14,
        "figure.titlesize": 19,
        "figure.titleweight": "bold",
        "lines.linewidth": 2.6,
        "savefig.dpi": 230,
    })
    return plt


def save_fig(fig, stem):
    import matplotlib.pyplot as plt
    fig.savefig(stem + ".png", dpi=230, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close(fig)


def safe_auc(y_true, y_score):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=np.float64)
    v = np.isfinite(y_score)
    y_true, y_score = y_true[v], y_score[v]
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {"auroc": None, "auprc": None, "pos_rate": float(np.mean(y_true)) if len(y_true) else 0.0, "n": int(len(y_true))}
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
        "pos_rate": float(np.mean(y_true)),
        "n": int(len(y_true)),
    }
