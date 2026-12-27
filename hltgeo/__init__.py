"""hltgeo: gated robust aggregation of neural pointmaps.

Public API
----------
aggregate(X, w, method="aniso_mcd_tukey_wgm", mask=None, device=None)
    Fuse candidate pointmaps X [M, N, 3] with confidences w [M, N] into [M, 3].
    Methods: see METHODS.

compiled_full_wgm(device=None, compile=True)
    Return the torch.compile'd fast anisotropic estimator used for the compiled
    speed benchmark (job 13). Falls back to eager execution if compilation fails.
"""
import numpy as np
import torch

from . import exp_common, round2_common, fast_aniso, fast_skip_aniso
from .paths import BASE, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, EXT_ROOT  # noqa: F401

BASELINES = ["conf_mean", "wgm", "unweighted_gm", "coord_median", "huber", "ransac", "gwgm_orig", "cgm_orig"]
OURS = ["tc_gwgm", "core_ft_mean", "aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean",
        "aniso_mcd_ft_wgm", "aniso_mcd_ft_mean", "fast_skip_aniso_wgm", "fast_skip_aniso_mean"]
METHODS = BASELINES + OURS

# Configuration of the compiled speed benchmark (job 13): flat-top gate, cap 4,
# adaptive ridge, reduced iteration counts, no agreement skip.
COMPILED_FULL_KW = dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", ridge=0.15,
                        adaptive_ridge=True, it_m0=8, it_core=4, it_est=10, skip_tau=0.0)

_FAST_SKIP = {
    "fast_skip_aniso_wgm": dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", ridge=0.15, adaptive_ridge=True,
                                w_power=1.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0),
    "fast_skip_aniso_mean": dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", ridge=0.15, adaptive_ridge=True,
                                 w_power=1.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0),
}


def _device(device):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def aggregate(X, w=None, method="aniso_mcd_tukey_wgm", mask=None, device=None, chunk=4096):
    """Aggregate candidate points.

    X: array or tensor [M, N, 3] (M pixels/sets, N candidates per set).
    w: confidences [M, N] (default: all ones).
    mask: optional bool [M, N], True = valid candidate.
    Returns a numpy array [M, 3].
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    X_np = X.detach().cpu().numpy() if torch.is_tensor(X) else np.asarray(X)
    X_np = np.asarray(X_np, dtype=np.float32)
    M, N, _ = X_np.shape
    if w is None:
        w_np = np.ones((M, N), dtype=np.float32)
    else:
        w_np = w.detach().cpu().numpy() if torch.is_tensor(w) else np.asarray(w)
        w_np = np.asarray(w_np, dtype=np.float32)
    mask_np = None if mask is None else (mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)).astype(bool)
    dev = _device(device)

    if method in round2_common.NEW_METHODS:
        return round2_common.run_methods(X_np, w_np, mask_np, methods=[method], device=str(dev), chunk=chunk)[method]
    if method in _FAST_SKIP:
        out = np.zeros((M, 3), dtype=np.float64)
        with torch.no_grad():
            for st in range(0, M, chunk * 8):
                en = min(M, st + chunk * 8)
                Xt = torch.as_tensor(X_np[st:en], device=dev)
                wt = torch.as_tensor(w_np[st:en], device=dev).clamp_min(1e-8)
                mt = None if mask_np is None else torch.as_tensor(mask_np[st:en], device=dev)
                out[st:en] = fast_skip_aniso.fast_skip_aniso_mcd(Xt, wt, mt, **_FAST_SKIP[method]).cpu().numpy()
        return out
    return exp_common.run_all_methods_batched(X_np, w_np, mask_np, device=str(dev), chunk=chunk)[method]


def compiled_full_wgm(device=None, compile=True):
    """Compiled fast anisotropic WGM estimator (job 13 speed benchmark).

    Returns a callable f(X, w) on torch tensors [M, N, 3], [M, N] -> [M, 3].
    """
    dev = _device(device)

    def fn(X, w):
        return fast_skip_aniso.fast_skip_aniso_mcd(X, w, **COMPILED_FULL_KW)

    if not compile:
        return fn
    try:
        compiled = torch.compile(fn, mode="reduce-overhead" if dev.type == "cuda" else "default")
    except Exception:  # pragma: no cover - compilation backends are optional
        return fn

    state = {"compiled": True}

    def wrapped(X, w):
        # torch.compile is lazy: backend failures (e.g. no C++ compiler on CPU)
        # surface on the first call, so fall back to eager execution there.
        if state["compiled"]:
            try:
                return compiled(X, w)
            except Exception as exc:  # pragma: no cover
                import warnings
                warnings.warn(f"torch.compile failed ({type(exc).__name__}); using eager execution")
                state["compiled"] = False
        return fn(X, w)

    return wrapped


__all__ = ["aggregate", "compiled_full_wgm", "METHODS", "BASELINES", "OURS"]
