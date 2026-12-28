"""fast_aniso.py -- fast variants of the anisotropic gated aggregators for batched GPU/CPU execution.

Identical to exp_common.batched_aniso_flat_top and round2_common.strict_core_aniso_diag except that
torch.linalg.eigh (cusolver batched, limited batch size) is replaced by the closed-form 3x3 solver in
fast_eigh.eigh3 (plain tensor ops, any batch size). No other change.
"""
import torch
from . import exp_common as EC
from . import round2_common as RC
from .exp_common import batched_unweighted_gm, batched_wgeomedian, EPS
from .fast_eigh import eigh3

EIGH = eigh3  # selectable: set to torch.linalg.eigh to recover the original path


def batched_aniso_flat_top_fast(X, w, mask=None, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean", ridge=0.1):
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m0 = batched_unweighted_gm(X, mask=mask, it=30)
    diff = X - m0[:, None, :]
    r0 = torch.linalg.norm(diff, dim=2)
    r0m = torch.where(mask, r0, torch.full_like(r0, float("nan")))
    s = torch.nanmedian(r0m, dim=1).values.clamp_min(1e-12)
    core = (r0 <= tau2 * s[:, None]) & mask
    core_cnt = core.sum(dim=1)
    fallback = (r0 <= s[:, None] * 1.01) & mask
    core = torch.where((core_cnt >= 4)[:, None], core, fallback)
    core_f = core.to(X.dtype)
    cnt = core_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_c = (core_f[..., None] * X).sum(dim=1) / cnt
    Z = (X - mean_c[:, None, :]) * core_f[..., None]
    C = torch.einsum("bni,bnj->bij", Z, Z) / (cnt[..., None] - 1.0).clamp_min(1.0)
    eye = torch.eye(3, device=X.device, dtype=X.dtype).unsqueeze(0)
    iso = (C[:, 0, 0] + C[:, 1, 1] + C[:, 2, 2]) / 3.0
    C = (1.0 - ridge) * C + ridge * iso[:, None, None] * eye
    ev, V = EIGH(C)
    ev_floor = (1e-5 * ev.max(dim=1, keepdim=True).values.clamp_min(1e-12))
    ev = torch.maximum(ev, ev_floor)
    Ci = torch.einsum("bik,bk,bjk->bij", V, 1.0 / ev, V)
    dm = torch.sqrt(torch.einsum("bni,bij,bnj->bn", diff, Ci, diff).clamp_min(0.0))
    dmm = torch.where(mask, dm, torch.full_like(dm, float("nan")))
    med_m = torch.nanmedian(dmm, dim=1).values.clamp_min(1e-12)
    u = dm * (s / med_m)[:, None] / s[:, None]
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


def strict_core_aniso_diag_fast(X, w, mask=None, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1):
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    m0 = batched_unweighted_gm(X, mask=mask, it=100)
    d = X - m0[:, None, :]
    r0 = torch.linalg.norm(d, dim=2)
    s = RC._nanmed(r0, mask).clamp_min(1e-12)
    n_valid = mask.sum(dim=1)
    k = torch.clamp(torch.ceil(0.5 * n_valid.float()).long(), min=4)
    k = torch.minimum(k, n_valid.clamp_min(1))
    r0_inf = torch.where(mask, r0, torch.full_like(r0, float("inf")))
    order = torch.argsort(r0_inf, dim=1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(N, device=X.device).expand(B, N))
    core = (rank < k[:, None]) & mask
    c_core = batched_wgeomedian(X, core.to(X.dtype), mask=core, it=60)
    Z = (X - c_core[:, None, :]) * core[..., None].to(X.dtype)
    cnt = core.sum(dim=1).to(X.dtype)
    C = torch.einsum("bni,bnj->bij", Z, Z) / (cnt - 1.0).clamp_min(1.0)[:, None, None]
    eye = torch.eye(3, device=X.device, dtype=X.dtype)[None]
    iso = torch.diagonal(C, dim1=1, dim2=2).sum(1) / 3.0
    C = (1.0 - ridge) * C + ridge * iso[:, None, None] * eye
    ev, V = EIGH(C)
    ev = torch.maximum(ev, 1e-6 * ev.max(dim=1, keepdim=True).values.clamp_min(EPS))
    C = torch.einsum("bik,bk,bjk->bij", V, ev, V)
    Ci = torch.einsum("bik,bk,bjk->bij", V, 1.0 / ev, V)
    dm = torch.sqrt(torch.einsum("bni,bij,bnj->bn", d, Ci, d).clamp_min(0.0))
    med_m = RC._nanmed(dm, mask).clamp_min(1e-12)
    u_m = dm / med_m[:, None]
    u_e = r0 / s[:, None]
    use_m = (n_valid >= 5)[:, None]
    u = torch.where(use_m, u_m, u_e)
    t = ((tau2 ** 2 - u ** 2) / (tau2 ** 2 - tau1 ** 2)).clamp(0.0, 1.0)
    g = torch.where(u <= tau1, torch.ones_like(u), t ** 2)
    g = torch.where(u >= tau2, torch.zeros_like(g), g)
    g = torch.where(mask, g, torch.zeros_like(g))
    wmed = RC._nanmed(w, mask)
    wbar = torch.minimum(w, cap * wmed[:, None]) if cap is not None else w
    wt = torch.where(mask, wbar * g, torch.zeros_like(g))
    if fusion == "wgm":
        est = batched_wgeomedian(X, wt, mask=mask & (wt > 0), init=m0, it=100)
        no_w = wt.sum(1) <= EPS
        est = torch.where(no_w[:, None], m0, est)
    else:
        sw = wt.sum(dim=1, keepdim=True)
        est = torch.where(sw > 0, (wt[..., None] * X).sum(dim=1) / sw.clamp_min(EPS), m0)
    lam1 = ev[:, 2]
    lam2 = ev[:, 1]
    v1 = V[:, :, 2]
    det_c = (ev[:, 0] * ev[:, 1] * ev[:, 2]).clamp_min(0.0)
    dm_masked_max = torch.where(mask, dm, torch.full_like(dm, -float("inf"))).max(dim=1).values
    jump = dm_masked_max / RC._nanmed(dm, mask).clamp_min(1e-12)
    return {
        "est": est, "anchor": m0, "scale_s": s, "gate_g": g, "u": u, "dM": dm,
        "cov": C, "eigvals": ev, "v1": v1, "lam1_over_lam2": lam1 / lam2.clamp_min(EPS),
        "lam1_over_trace": lam1 / ev.sum(1).clamp_min(EPS),
        "aniso_volume": det_c ** (1.0 / 6.0), "jump_ratio": jump, "core": core,
        "supp_rate": (torch.where(mask, 1.0 - g, torch.zeros_like(g)).sum(1) / n_valid.clamp_min(1).to(X.dtype)),
    }
