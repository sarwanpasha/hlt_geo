"""fast_skip_aniso.py -- Fast Agreement-Gated Anisotropic MCD Pointmap Aggregation.

Accelerates strict 50%-core anisotropic MCD gating (round2_common / fast_aniso) via:
1. Warm-started Weiszfeld initialized from the coordinate-wise median (converges in ~10-15 iters vs 100).
2. Agreement Skip-Gate: pixels where max_i ||x_i - m_coord|| <= skip_tau * s_coord have no outlier
   candidates and bypass 3x3 MCD covariance + eigendecomposition entirely, using fast capped
   confidence-weighted fusion directly. Corrupted / conflicting pixels (r_max > skip_tau * s_coord)
   route 100% to the full 50%-breakdown anisotropic MCD path.
3. Closed-form 3x3 symmetric eigensolver (fast_eigh.eigh_3x3) and optional adaptive small-sample
   covariance shrinkage.
"""
import torch
from . import round2_common as RC
from .fast_eigh import eigh3

EPS = 1e-12


def _coord_median(X, mask):
    """Fast masked coordinate-wise median [B, N, 3] -> [B, 3]."""
    B, N, D = X.shape
    if mask is None:
        srt, _ = torch.sort(X, dim=1)
        lo = srt[:, (N - 1) // 2, :]
        hi = srt[:, N // 2, :]
        return 0.5 * (lo + hi)
    Xm = torch.where(mask[..., None], X, torch.full_like(X, float("inf")))
    srt, _ = torch.sort(Xm, dim=1)
    n = mask.sum(dim=1).clamp_min(1)
    idx_lo = ((n - 1) // 2)[:, None, None].expand(B, 1, D)
    idx_hi = (n // 2)[:, None, None].expand(B, 1, D)
    lo = torch.gather(srt, 1, idx_lo).squeeze(1)
    hi = torch.gather(srt, 1, idx_hi).squeeze(1)
    return 0.5 * (lo + hi)


def _fast_wgm(X, w, mask, init, it=12, eps=1e-7):
    """Warm-started Weiszfeld geometric median [B, N, 3] -> [B, 3]."""
    y = init.clone()
    wf = torch.where(mask, w, torch.zeros_like(w))
    for _ in range(it):
        d = torch.linalg.norm(X - y[:, None, :], dim=2).clamp_min(eps)
        inv = wf / d
        s = inv.sum(dim=1, keepdim=True)
        y = torch.where(s > 0, (inv[..., None] * X).sum(dim=1) / s.clamp_min(EPS), y)
    return y


def _aniso_mcd_core(X, w, mask, m_init, tau1=1.0, tau2=3.5, cap=2.0, fusion="wgm",
                    ridge=0.1, adaptive_ridge=False, w_power=1.0,
                    it_m0=12, it_core=8, it_est=15):
    """Run strict 50%-core anisotropic MCD on a batch [B, N, 3]."""
    B, N, _ = X.shape
    if B == 0:
        return torch.empty((0, 3), dtype=X.dtype, device=X.device)
    if mask is None:
        mask = torch.ones((B, N), dtype=torch.bool, device=X.device)
    ones = torch.ones((B, N), dtype=X.dtype, device=X.device)
    m0 = _fast_wgm(X, ones, mask, m_init, it=it_m0)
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

    # Core center: warm-started from m0
    c_core = _fast_wgm(X, core.to(X.dtype), core, m0, it=it_core)
    Z = (X - c_core[:, None, :]) * core[..., None].to(X.dtype)
    cnt = core.sum(dim=1).to(X.dtype)
    C = torch.einsum("bni,bnj->bij", Z, Z) / (cnt - 1.0).clamp_min(1.0)[:, None, None]
    eye = torch.eye(3, device=X.device, dtype=X.dtype)[None]
    iso = torch.diagonal(C, dim1=1, dim2=2).sum(1) / 3.0
    if adaptive_ridge:
        r_eff = torch.clamp(1.5 / cnt.clamp_min(1.0), min=ridge, max=0.5)[:, None, None]
    else:
        r_eff = ridge
    C = (1.0 - r_eff) * C + r_eff * iso[:, None, None] * eye
    ev, V = eigh3(C)
    ev = torch.maximum(ev, 1e-6 * ev.max(dim=1, keepdim=True).values.clamp_min(EPS))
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

    wp = w.clamp_min(EPS) ** w_power if w_power != 1.0 else w
    wmed = RC._nanmed(wp, mask)
    wbar = torch.minimum(wp, cap * wmed[:, None]) if cap is not None else wp
    wt = torch.where(mask, wbar * g, torch.zeros_like(g))
    if fusion == "wgm":
        est = _fast_wgm(X, wt, mask & (wt > 0), m0, it=it_est)
        no_w = wt.sum(1) <= EPS
        est = torch.where(no_w[:, None], m0, est)
    else:
        sw = wt.sum(dim=1, keepdim=True)
        est = torch.where(sw > 0, (wt[..., None] * X).sum(dim=1) / sw.clamp_min(EPS), m0)
    return est


def fast_skip_aniso_mcd(X, w, mask=None, tau1=1.0, tau2=3.5, cap=2.0, fusion="wgm",
                        ridge=0.1, adaptive_ridge=False, w_power=1.0,
                        it_m0=12, it_core=8, it_est=15, skip_tau=3.0,
                        return_active_frac=False):
    """Agreement-gated fast anisotropic MCD estimator.
    When skip_tau > 0, pixels with max_i ||x_i - m_coord|| <= skip_tau * med_i ||x_i - m_coord||
    take the fast capped-weighted fusion path; all other pixels take the full anisotropic MCD path.
    """
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones((B, N), dtype=torch.bool, device=X.device)
    m_coord = _coord_median(X, mask)

    if skip_tau is None or skip_tau <= 0.0:
        est = _aniso_mcd_core(X, w, mask, m_coord, tau1=tau1, tau2=tau2, cap=cap,
                              fusion=fusion, ridge=ridge, adaptive_ridge=adaptive_ridge,
                              w_power=w_power, it_m0=it_m0, it_core=it_core, it_est=it_est)
        return (est, 1.0) if return_active_frac else est

    r_c = torch.linalg.norm(X - m_coord[:, None, :], dim=2)
    s_c = RC._nanmed(r_c, mask).clamp_min(1e-12)
    r_max = torch.where(mask, r_c, torch.zeros_like(r_c)).max(dim=1).values
    active = r_max > (skip_tau * s_c)

    # Fast path for agreeing pixels (capped confidence-weighted fusion)
    wp = w.clamp_min(EPS) ** w_power if w_power != 1.0 else w
    wmed = RC._nanmed(wp, mask)
    wbar = torch.minimum(wp, cap * wmed[:, None]) if cap is not None else wp
    wf = torch.where(mask, wbar, torch.zeros_like(wbar))
    if fusion == "wgm":
        # 5 warm-started Weiszfeld steps on agreeing pixels
        est = _fast_wgm(X, wf, mask, m_coord, it=5)
    else:
        sw = wf.sum(dim=1, keepdim=True)
        est = torch.where(sw > 0, (wf[..., None] * X).sum(dim=1) / sw.clamp_min(EPS), m_coord)

    act_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
    act_frac = float(act_idx.numel()) / float(max(B, 1))
    if act_idx.numel() > 0:
        est_act = _aniso_mcd_core(
            X[act_idx], w[act_idx], mask[act_idx], m_coord[act_idx],
            tau1=tau1, tau2=tau2, cap=cap, fusion=fusion,
            ridge=ridge, adaptive_ridge=adaptive_ridge, w_power=w_power,
            it_m0=it_m0, it_core=it_core, it_est=it_est,
        )
        est[act_idx] = est_act

    return (est, act_frac) if return_active_frac else est
