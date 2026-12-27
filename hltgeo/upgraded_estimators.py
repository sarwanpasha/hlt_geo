"""
upgraded_estimators.py -- breakdown-proof, efficiency-preserving gated aggregators
for redundant neural pointmap predictions, plus the original baselines.

Drop-in API (same signature as repo/code/aggregators.py):
    est = fn(X, w)          X: (N,3) float array of candidate 3D points
                            w: (N,)  positive confidences
Batched torch API (GPU-ready, e.g. GH200):
    est = batched_aggregate(X, w, method="flat_wgm", mask=None)
                            X: (B,N,3), w: (B,N), mask: (B,N) bool (True = valid)

All estimators are deterministic (fixed seeds inside RANSAC / core-radius subsampling).

Upgraded family (finite-support flat-top gate):
  1. anchor   m0 = unweighted geometric median (breakdown 1/2), optionally replaced by a
              density-core anchor when that core is tighter and keeps >= majority support.
  2. scale    s  = median_i ||x_i - m0||  (robust for eps < 1/2), optionally the
              inflation-immune core radius r_q.
  3. weights  wbar_i = min(w_i, c * median_j w_j)                  (confidence cap)
              u_i    = ||x_i - m0|| / s   (or Mahalanobis radius in whitened coordinates)
              g(u)   = 1                                   if u <= tau1   (flat top)
                     = ((tau2^2 - u^2)/(tau2^2 - tau1^2))^2  if tau1 < u < tau2 (Tukey taper)
                     = 0                                   if u >= tau2   (finite support)
              wt_i   = wbar_i * g(u_i)
  4. fusion   weighted geometric median (flat_wgm) or weighted mean / IRLS (flat_mean)
              of the gated weights. Optional second gating pass re-centred at the first
              fusion result (recentre=True).

Breakdown argument (eps < 1/2, arbitrary positions AND arbitrary confidences):
  * m0 is the unweighted geometric median, bounded for eps < 1/2.
  * s = median residual about m0: at most half the residuals can be driven to infinity by
    the adversary, so s is bounded above by an inlier residual; s is bounded below because
    the majority inliers cannot all collapse onto m0 unless they coincide.
  * every point with ||x_i - m0|| >= tau2 * s gets g = 0 exactly, whatever its confidence.
  * the weighted geometric median and the weighted mean both lie in the convex hull of the
    points with positive weight, all of which lie in the ball of radius tau2 * s about m0.
  * hence the estimate is bounded whenever eps < 1/2: finite-sample breakdown point 1/2
    under joint position/confidence contamination.
"""
import math
import numpy as np

EPS = 1e-12

# ----------------------------------------------------------------------------- core solvers
def wmean(X, w):
    w = np.asarray(w, float)
    sw = w.sum()
    if sw <= 0:
        return X.mean(0)
    return (w[:, None] * X).sum(0) / sw

def wgeomedian(X, w=None, it=200, tol=1e-10, m0=None):
    """Weighted geometric median by Weiszfeld with Vardi-Zhang style handling of data points."""
    X = np.asarray(X, float)
    n = len(X)
    if n == 1:
        return X[0].copy()
    w = np.ones(n) if w is None else np.asarray(w, float)
    if w.sum() <= 0:
        w = np.ones(n)
    m = np.median(X, 0) if m0 is None else np.array(m0, float)
    for _ in range(it):
        d = np.linalg.norm(X - m, axis=1)
        nz = d > 1e-12
        if not nz.any():
            return m
        wd = w[nz] / d[nz]
        T = (wd[:, None] * X[nz]).sum(0) / wd.sum()
        # mass sitting exactly at m
        eta = w[~nz].sum()
        if eta > 0:
            r = wd.sum() * (T - m)
            rn = np.linalg.norm(r)
            if rn <= eta:
                return m  # m is a data point and satisfies the optimality condition
            m_new = (1 - eta / rn) * T + (eta / rn) * m
        else:
            m_new = T
        if np.linalg.norm(m_new - m) < tol:
            m = m_new
            break
        m = m_new
    return m

def coord_median(X, w=None):
    return np.median(X, axis=0)

def conf_mean(X, w):
    return wmean(X, w)

def geomedian(X, w=None):
    return wgeomedian(X, None)

def weighted_l1(X, w):
    """Confidence-weighted geometric median = DUSt3R's default confidence-weighted L1 objective."""
    return wgeomedian(X, w)

def trimmed_mean(X, w, tr=0.25):
    c = np.median(X, 0)
    d = np.linalg.norm(X - c, axis=1)
    keep = d <= np.quantile(d, 1 - tr)
    if keep.sum() == 0:
        keep = np.ones(len(X), bool)
    return wmean(X[keep], w[keep])

def ransac(X, w, it=100, seed=0):
    rng = np.random.RandomState(seed)
    best, bi = None, -1
    n = len(X)
    for _ in range(it):
        j = rng.randint(n)
        d = np.linalg.norm(X - X[j], axis=1)
        inl = d <= np.median(d)
        if inl.sum() > bi:
            bi, best = inl.sum(), inl
    if best is None:
        best = np.ones(n, bool)
    return wmean(X[best], w[best])

def huber(X, w, c=1.345, it=60):
    """Huber M-estimator (monotone psi, NOT redescending), confidence-weighted, as in the repo."""
    m = wmean(X, w)
    for _ in range(it):
        d = np.linalg.norm(X - m, axis=1) + 1e-9
        s = np.median(d) + 1e-9
        u = d / s
        wt = np.where(u <= c, 1.0, c / u) * w
        nm = wmean(X, wt)
        if np.linalg.norm(nm - m) < 1e-8:
            m = nm
            break
        m = nm
    return m

def tukey(X, w, c=4.685, it=60):
    m = wmean(X, w)
    for _ in range(it):
        d = np.linalg.norm(X - m, axis=1) + 1e-9
        s = np.median(d) + 1e-9
        u = d / s
        wt = np.where(u <= c, (1 - (u / c) ** 2) ** 2, 0.0) * w
        if wt.sum() <= 0:
            break
        nm = wmean(X, wt)
        if np.linalg.norm(nm - m) < 1e-8:
            m = nm
            break
        m = nm
    return m

# ----------------------------------------------------------------------------- original ours
def gwgm_original(X, w, beta=4.0):
    """Exact copy of aggregators.gwgm."""
    X = np.asarray(X, float)
    med0 = _wg_repo(X, np.ones(len(X)))
    dist = np.linalg.norm(X - med0, axis=1)
    mad = np.median(dist) + 1e-6
    wg = w * np.exp(-beta * dist / mad)
    if wg.sum() <= 0:
        wg = np.exp(-beta * dist / mad) + 1e-9
    return _wg_repo(X, wg)

def _wg_repo(X, w, it=100):
    m = np.average(X, axis=0, weights=w)
    for _ in range(it):
        d = np.linalg.norm(X - m, axis=1) + 1e-9
        wt = w / d
        nm = (wt[:, None] * X).sum(0) / wt.sum()
        if np.linalg.norm(nm - m) < 1e-8:
            m = nm
            break
        m = nm
    return m

def _coreradius(X, frac=0.5):
    N = len(X)
    k = int(np.ceil(frac * N))
    idx = np.random.RandomState(0).choice(N, min(N, 80), replace=False)
    best = np.inf
    for j in idx:
        d = np.partition(np.linalg.norm(X - X[j], axis=1), min(k - 1, N - 1))[min(k - 1, N - 1)]
        best = min(best, d)
    return best + 1e-9

def _densest(X, r):
    idx = np.random.RandomState(1).choice(len(X), min(len(X), 80), replace=False)
    cnt = [np.sum(np.linalg.norm(X - X[j], axis=1) <= r) for j in idx]
    return X[idx[int(np.argmax(cnt))]]

def _refine(X, a, r, iters=3):
    for _ in range(iters):
        dist = np.linalg.norm(X - a, axis=1)
        core = dist <= 1.5 * r
        if core.sum() < 4:
            core = dist <= np.quantile(dist, 0.5)
        a = _wg_repo(X[core], np.ones(core.sum()))
    return a

def cgm_original(X, w, beta=4.0, frac=0.5, iters=3):
    """Exact copy of aggregators.cgm."""
    X = np.asarray(X, float)
    if len(X) < 4:
        return _wg_repo(X, w)
    r = _coreradius(X, frac)
    cands = [_refine(X, _wg_repo(X, np.ones(len(X))), r, iters), _refine(X, _densest(X, r), r, iters)]
    scores = [np.sum(np.linalg.norm(X - a, axis=1) <= r) for a in cands]
    a = cands[int(np.argmax(scores))]
    dist = np.linalg.norm(X - a, axis=1)
    wg = w * np.exp(-beta * dist / r)
    if wg.sum() <= 0:
        wg = np.exp(-beta * dist / r) + 1e-9
    return _wg_repo(X, wg)

# ----------------------------------------------------------------------------- upgraded family
def core_radius(X, frac=0.5, max_seeds=64):
    """Smallest radius of a ball centred at a data point containing ceil(frac*N) points."""
    N = len(X)
    k = min(N - 1, max(0, int(np.ceil(frac * N)) - 1))
    if N > max_seeds:
        idx = np.random.RandomState(0).choice(N, max_seeds, replace=False)
    else:
        idx = np.arange(N)
    D = np.linalg.norm(X[idx][:, None, :] - X[None, :, :], axis=2)
    kth = np.partition(D, k, axis=1)[:, k]
    return float(kth.min())

def density_core_anchor(X, frac=0.5, iters=3):
    r = core_radius(X, frac) + 1e-12
    N = len(X)
    idx = np.arange(N) if N <= 64 else np.random.RandomState(1).choice(N, 64, replace=False)
    D = np.linalg.norm(X[idx][:, None, :] - X[None, :, :], axis=2)
    a = X[idx[int(np.argmax((D <= r).sum(1)))]].copy()
    for _ in range(iters):
        dist = np.linalg.norm(X - a, axis=1)
        core = dist <= 1.5 * r
        if core.sum() < 4:
            core = dist <= np.quantile(dist, 0.5)
        a = wgeomedian(X[core])
    return a, r

def flat_top_gate(u, tau1, tau2, shape="tukey"):
    u = np.asarray(u, float)
    g = np.zeros_like(u)
    inside = u <= tau1
    g[inside] = 1.0
    mid = (u > tau1) & (u < tau2)
    if shape == "tukey":
        t = (tau2 ** 2 - u[mid] ** 2) / (tau2 ** 2 - tau1 ** 2)
        g[mid] = t ** 2
    elif shape == "cosine":
        t = (u[mid] - tau1) / (tau2 - tau1)
        g[mid] = 0.5 * (1 + np.cos(np.pi * t))
    elif shape == "hard":
        g[u < tau2] = 1.0
    else:
        raise ValueError(shape)
    return g

def cap_confidence(w, c):
    w = np.asarray(w, float)
    if c is None or not np.isfinite(c):
        return w.copy()
    return np.minimum(w, c * np.median(w))

def _robust_cov(Y, ridge=0.1):
    """Covariance of core points, shrunk toward its isotropic average (keeps equivariance)."""
    n = len(Y)
    if n < 4:
        return np.eye(3)
    Z = Y - wgeomedian(Y)  # equivariant centre (coordinate median would break SO(3) equivariance)
    C = Z.T @ Z / max(n - 1, 1)
    iso = np.trace(C) / 3.0
    C = (1 - ridge) * C + ridge * iso * np.eye(3)
    # floor eigenvalues to avoid degeneracy
    ev, V = np.linalg.eigh(C)
    ev = np.maximum(ev, 1e-6 * max(ev.max(), EPS))
    return (V * ev) @ V.T

class FlatTopGated:
    """Configurable finite-support flat-top gated aggregator.

    anchor : 'gm' (unweighted geometric median) or 'core' (density-core anchor chosen only
             when it has >= majority support and is tighter; falls back to gm otherwise)
    scale  : 'median' (median residual about anchor) or 'core' (core radius r_q)
    fusion : 'wgm' (weighted geometric median) or 'mean' (gated confidence-weighted mean)
    metric : 'euclid' or 'mahal' (whitened by robust core covariance; SO(3)-equivariant)
    cap    : confidence cap c (None = no cap)
    """
    def __init__(self, tau1=2.0, tau2=3.5, cap=3.0, anchor="gm", scale="median",
                 fusion="wgm", metric="euclid", shape="tukey", recentre=False,
                 core_frac=0.5, ridge=0.1, name=None):
        self.tau1, self.tau2, self.cap = tau1, tau2, cap
        self.anchor, self.scale, self.fusion = anchor, scale, fusion
        self.metric, self.shape, self.recentre = metric, shape, recentre
        self.core_frac, self.ridge = core_frac, ridge
        self.name = name or f"flat_{fusion}"

    def _anchor_scale(self, X):
        m_gm = wgeomedian(X)
        anchor = m_gm
        if self.anchor == "core" and len(X) >= 4:
            a_core, r = density_core_anchor(X, self.core_frac)
            # adopt the core anchor only if it keeps majority support within 1.5 r
            sup_core = np.mean(np.linalg.norm(X - a_core, axis=1) <= 1.5 * r)
            sup_gm = np.mean(np.linalg.norm(X - m_gm, axis=1) <= 1.5 * r)
            if sup_core >= 0.5 and sup_core >= sup_gm:
                anchor = a_core
        d = np.linalg.norm(X - anchor, axis=1)
        if self.scale == "core":
            s = core_radius(X, self.core_frac)
            # core radius is a k-NN radius, comparable to a high inlier quantile; rescale to
            # median-residual units so tau values keep the same meaning
            s_med = np.median(d)
            s = min(s, 3.0 * s_med) if s_med > 0 else s
        else:
            s = np.median(d)
        s = max(float(s), 1e-12)
        return anchor, s

    def weights(self, X, w, anchor, s):
        d = X - anchor
        if self.metric == "mahal":
            r0 = np.linalg.norm(d, axis=1)
            core = r0 <= self.tau2 * s
            if core.sum() < 4:
                core = r0 <= np.quantile(r0, 0.5)
            C = _robust_cov(X[core], self.ridge)
            Ci = np.linalg.inv(C)
            # normalise so that the Mahalanobis radius has the same median scale as Euclidean
            dm = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, Ci, d), 0))
            med_e = np.median(r0) + EPS
            med_m = np.median(dm) + EPS
            u = dm * (med_e / med_m) / s
        else:
            u = np.linalg.norm(d, axis=1) / s
        g = flat_top_gate(u, self.tau1, self.tau2, self.shape)
        return cap_confidence(w, self.cap) * g

    def __call__(self, X, w):
        X = np.asarray(X, float)
        w = np.asarray(w, float)
        n = len(X)
        if n == 0:
            return np.full(3, np.nan)
        if n <= 2:
            return wmean(X, np.maximum(w, EPS))
        anchor, s = self._anchor_scale(X)
        wt = self.weights(X, w, anchor, s)
        if wt.sum() <= 0:
            return anchor
        fuse = (lambda Z, ww, init: wgeomedian(Z, ww, m0=init)) if self.fusion == "wgm" else (lambda Z, ww, init: wmean(Z, ww))
        keep = wt > 0
        est = fuse(X[keep], wt[keep], anchor)
        if self.recentre:
            # second pass: re-gate around the first estimate with the SAME robust scale s
            d = X - est
            if self.metric == "mahal":
                wt2 = self.weights(X, w, est, s)
            else:
                wt2 = cap_confidence(w, self.cap) * flat_top_gate(np.linalg.norm(d, axis=1) / s, self.tau1, self.tau2, self.shape)
            if wt2.sum() > 0:
                k2 = wt2 > 0
                est = fuse(X[k2], wt2[k2], est)
        return est

# named upgraded variants ---------------------------------------------------------
class CoreAnchoredAdaptive:
    """Core-anchored flat-top gate with a coherent-secondary-mode switch.

    Default (efficiency) branch: wide flat top (tau1, tau2) = (2.0, 3.5) in median-residual units,
    confidence cap c = 3, fusion = capped confidence-weighted mean of the retained points.
    Robust branch, used only when a coherent secondary mode is detected: tight flat top
    (1.0, 1.6) followed by the weighted geometric median.

    Detection (Euclidean distances only, hence rotation equivariant): with core radius r_q
    (q = 1/2) and core anchor a, flag if at least min_frac of the points AND at least 2 points
    satisfy ||x_i - a|| > sep * r_q, those points form a tight group (median distance to their
    own geometric median < 0.5 * distance from that median to a), and they are a minority.

    Both branches have finite support around an anchor that is bounded for eps < 1/2, and the
    switch is a function of the sample, so the combined estimator keeps breakdown 1/2 under
    arbitrary positions and arbitrary confidences.
    """
    def __init__(self, wide=(2.0, 3.5), tight=(1.0, 1.6), cap=3.0, sep=1.5, min_frac=0.15,
                 eff_fusion="mean", name="CA-FT-Adapt"):
        self.eff = FlatTopGated(tau1=wide[0], tau2=wide[1], cap=cap, anchor="core", scale="median", fusion=eff_fusion)
        self.rob = FlatTopGated(tau1=tight[0], tau2=tight[1], cap=cap, anchor="core", scale="median", fusion="wgm")
        self.sep, self.min_frac, self.name = sep, min_frac, name
        self.last_flag = None

    def flag(self, X):
        X = np.asarray(X, float)
        if len(X) < 6:
            return False
        anchor, _ = self.rob._anchor_scale(X)
        d = np.linalg.norm(X - anchor, axis=1)
        r = core_radius(X, 0.5) + 1e-12
        out = d > self.sep * r
        if out.mean() < self.min_frac or out.sum() < 2 or out.mean() >= 0.5:
            return False
        Xo = X[out]
        co = wgeomedian(Xo)
        spread = np.median(np.linalg.norm(Xo - co, axis=1))
        return bool(spread < 0.5 * np.linalg.norm(co - anchor))

    def __call__(self, X, w):
        X = np.asarray(X, float)
        w = np.asarray(w, float)
        if len(X) <= 2:
            return wmean(X, np.maximum(w, EPS))
        fl = self.flag(X)
        self.last_flag = fl
        return self.rob(X, w) if fl else self.eff(X, w)


def make_variants():
    V = {}
    V["TC-GWGM"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm", name="TC-GWGM")
    V["FT-Mean"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="mean", name="FT-Mean")
    V["FT-Mean-RC"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="mean", recentre=True, name="FT-Mean-RC")
    V["FT-WGM-RC"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm", recentre=True, name="FT-WGM-RC")
    V["Core-FT-WGM"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, anchor="core", scale="core", fusion="wgm", name="Core-FT-WGM")
    V["Core-FT-Mean"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, anchor="core", scale="core", fusion="mean", name="Core-FT-Mean")
    V["Aniso-FT-WGM"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, anchor="core", fusion="wgm", metric="mahal", name="Aniso-FT-WGM")
    V["Aniso-FT-Mean"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, anchor="core", fusion="mean", metric="mahal", name="Aniso-FT-Mean")
    V["CA-FT-Mean"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, anchor="core", scale="median", fusion="mean", name="CA-FT-Mean")
    V["CA-FT-WGM"] = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, anchor="core", scale="median", fusion="wgm", name="CA-FT-WGM")
    V["CA-FT-Adapt"] = CoreAnchoredAdaptive(name="CA-FT-Adapt")
    V["CA-FT-Adapt-WGM"] = CoreAnchoredAdaptive(eff_fusion="wgm", name="CA-FT-Adapt-WGM")
    return V

def baselines():
    B = {
        "Confidence mean": conf_mean,
        "Unweighted GM": geomedian,
        "Weighted GM (L1)": weighted_l1,
        "Coord. median": coord_median,
        "Huber": huber,
        "Tukey": tukey,
        "Trimmed mean": trimmed_mean,
        "RANSAC": ransac,
        "Original GWGM": gwgm_original,
        "Original CGM": cgm_original,
    }
    return B

# ----------------------------------------------------------------------------- batched torch
def _torch():
    import torch
    return torch

def batched_wgeomedian(X, w, mask=None, it=100, tol=1e-9, init=None):
    """X (B,N,3), w (B,N), mask (B,N) bool. Returns (B,3)."""
    torch = _torch()
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    w = torch.where(mask, w, torch.zeros_like(w))
    if init is None:
        Xm = torch.where(mask[..., None], X, torch.full_like(X, float("nan")))
        m = torch.nanmedian(Xm, dim=1).values
    else:
        m = init.clone()
    for _ in range(it):
        d = torch.linalg.norm(X - m[:, None, :], dim=2)
        nz = (d > 1e-12) & mask
        wd = torch.where(nz, w / d.clamp_min(1e-12), torch.zeros_like(w))
        sw = wd.sum(1, keepdim=True).clamp_min(EPS)
        T = (wd[..., None] * X).sum(1) / sw
        eta = torch.where(mask & ~nz, w, torch.zeros_like(w)).sum(1, keepdim=True)
        r = sw * (T - m)
        rn = torch.linalg.norm(r, dim=1, keepdim=True)
        at_data = eta > 0
        factor = torch.where(rn > eta, 1 - eta / rn.clamp_min(EPS), torch.zeros_like(rn))
        m_new = torch.where(at_data, m + factor * (T - m), T)
        m = m_new
    return m

def batched_flat_top(X, w, mask=None, tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm", recentre=False):
    """Batched finite-support flat-top gated estimator (Euclidean metric, GM anchor)."""
    torch = _torch()
    B, N, _ = X.shape
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=X.device)
    ones = mask.to(X.dtype)
    m0 = batched_wgeomedian(X, ones, mask)
    d = torch.linalg.norm(X - m0[:, None, :], dim=2)
    dm = torch.where(mask, d, torch.full_like(d, float("nan")))
    s = torch.nanmedian(dm, dim=1).values.clamp_min(1e-12)
    wm = torch.where(mask, w, torch.full_like(w, float("nan")))
    wmed = torch.nanmedian(wm, dim=1).values
    wbar = torch.minimum(w, cap * wmed[:, None]) if cap is not None else w

    def gate_from(center):
        dd = torch.linalg.norm(X - center[:, None, :], dim=2) / s[:, None]
        t = ((tau2 ** 2 - dd ** 2) / (tau2 ** 2 - tau1 ** 2)).clamp(0, 1)
        g = torch.where(dd <= tau1, torch.ones_like(dd), t ** 2)
        g = torch.where(dd >= tau2, torch.zeros_like(g), g)
        return torch.where(mask, wbar * g, torch.zeros_like(g))

    def fuse(wt, init):
        if fusion == "wgm":
            return batched_wgeomedian(X, wt, mask & (wt > 0), init=init)
        sw = wt.sum(1, keepdim=True)
        est = (wt[..., None] * X).sum(1) / sw.clamp_min(EPS)
        return torch.where(sw > 0, est, init)

    est = fuse(gate_from(m0), m0)
    if recentre:
        est = fuse(gate_from(est), est)
    return est

def batched_aggregate(X, w, method="flat_wgm", mask=None, **kw):
    torch = _torch()
    if method == "flat_wgm":
        return batched_flat_top(X, w, mask, fusion="wgm", **kw)
    if method == "flat_mean":
        return batched_flat_top(X, w, mask, fusion="mean", **kw)
    if method == "conf_mean":
        if mask is not None:
            w = torch.where(mask, w, torch.zeros_like(w))
        return (w[..., None] * X).sum(1) / w.sum(1, keepdim=True).clamp_min(EPS)
    if method == "coord_median":
        Xm = X if mask is None else torch.where(mask[..., None], X, torch.full_like(X, float("nan")))
        return torch.nanmedian(Xm, dim=1).values
    if method == "geomedian":
        B, N, _ = X.shape
        ones = torch.ones(B, N, device=X.device, dtype=X.dtype)
        return batched_wgeomedian(X, ones, mask)
    raise ValueError(method)
