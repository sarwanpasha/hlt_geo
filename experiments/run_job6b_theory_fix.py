import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 6b: Corrected Breakdown Proof (Reviewer 2 Counterexample) & Deep Fig. 2 Anisotropy/SO(3) Diagnosis.
Runs in parallel across 64 CPU cores on a GPU cluster (-p gg).
Saves JSON, CSV, and publication-ready PNG/PDF figures to:
  $RESULTS_ROOT/job6b_theory_fix/
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = HLTGEO_ROOT

from hltgeo.upgraded_estimators import (
    wgeomedian,
    FlatTopGated,
    conf_mean,
    weighted_l1,
    geomedian,
    coord_median,
    huber,
    gwgm_original,
    cgm_original,
    cap_confidence,
    flat_top_gate,
    core_radius,
    density_core_anchor,
)
from hltgeo.exp_common import save_json, save_summary_csv

OUT_DIR = f"{RESULTS_ROOT}/job6b_theory_fix"
os.makedirs(OUT_DIR, exist_ok=True)
N_WORKERS = min(64, os.cpu_count() or 8)
EPS = 1e-12


# ---------------------------------------------------------------------------
# Log-space exact original GWGM & CGM (avoids float64 underflow/overflow so
# the mathematical 0% breakdown point of exp(-beta*d/s) is tested honestly!)
# ---------------------------------------------------------------------------
def _logspace_weights(log_w):
    m = float(np.max(log_w))
    z = np.exp(np.clip(log_w - m, -700.0, 0.0))
    s = float(np.sum(z))
    return z / max(s, EPS)


def gwgm_orig_logspace(X, w, beta=4.0):
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    m0 = wgeomedian(X, np.ones(len(X)), it=100)
    d = np.linalg.norm(X - m0[None, :], axis=1)
    s = float(np.median(d)) + 1e-6
    log_wt = np.log(np.maximum(w, 1e-300)) - beta * (d / s)
    wt = _logspace_weights(log_wt)
    return wgeomedian(X, wt, it=100, m0=m0)


def cgm_orig_logspace(X, w, beta=4.0, frac=0.5):
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    if len(X) < 4:
        return wgeomedian(X, _logspace_weights(np.log(np.maximum(w, 1e-300))))
    a_core, r = density_core_anchor(X, frac=frac, iters=3)
    m0 = wgeomedian(X, np.ones(len(X)), it=100)
    # Pick denser anchor matching cgm_original
    s_core = int(np.sum(np.linalg.norm(X - a_core[None, :], axis=1) <= r))
    s_gm = int(np.sum(np.linalg.norm(X - m0[None, :], axis=1) <= r))
    a = a_core if s_core >= s_gm else m0
    d = np.linalg.norm(X - a[None, :], axis=1)
    r_eff = max(float(r), 1e-6)
    log_wt = np.log(np.maximum(w, 1e-300)) - beta * (d / r_eff)
    wt = _logspace_weights(log_wt)
    return wgeomedian(X, wt, it=100, m0=a)


def wgm_logspace(X, w):
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    wt = _logspace_weights(np.log(np.maximum(w, 1e-300)))
    return wgeomedian(X, wt, it=100)


def conf_mean_logspace(X, w):
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    wt = _logspace_weights(np.log(np.maximum(w, 1e-300)))
    return np.sum(wt[:, None] * X, axis=0)


# ---------------------------------------------------------------------------
# Principled Fixed-Rule Candidates (Zero Test-Set Tuning)
# ---------------------------------------------------------------------------
def _strict_core_cov(X, m0, s, ridge=0.1):
    """SO(3)-equivariant covariance estimated ONLY on the strict 50% core (r0 <= s)
    so up to 49% coherent outliers cannot contaminate the Mahalanobis metric!
    """
    d = X - m0[None, :]
    r0 = np.linalg.norm(d, axis=1)
    # Strict tightest 50% points (at least 4 points)
    k = max(4, int(np.ceil(0.5 * len(X))))
    idx = np.argsort(r0)[:k]
    Y = X[idx]
    Z = Y - wgeomedian(Y, np.ones(len(Y)), it=60)
    C = (Z.T @ Z) / max(len(Y) - 1, 1)
    iso = float(np.trace(C)) / 3.0
    C = (1.0 - ridge) * C + ridge * iso * np.eye(3)
    ev, V = np.linalg.eigh(C)
    ev = np.maximum(ev, 1e-6 * max(float(ev.max()), EPS))
    return (V * ev) @ V.T


class StrictCoreAnisoGated:
    """SO(3)-equivariant Mahalanobis-whitened gated estimator using strict 50% core covariance
    + confidence cap + finite-support Tukey/flat-top gate.
    """
    def __init__(self, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1):
        self.tau1, self.tau2, self.cap, self.fusion, self.ridge = tau1, tau2, cap, fusion, ridge

    def __call__(self, X, w):
        X = np.asarray(X, float)
        w = np.asarray(w, float)
        m0 = wgeomedian(X, np.ones(len(X)), it=100)
        d = X - m0[None, :]
        r0 = np.linalg.norm(d, axis=1)
        s = max(float(np.median(r0)), 1e-12)
        if len(X) >= 5:
            C = _strict_core_cov(X, m0, s, ridge=self.ridge)
            Ci = np.linalg.inv(C)
            dm = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, Ci, d), 0.0))
            med_m = max(float(np.median(dm)), 1e-12)
            u = dm / med_m
        else:
            u = r0 / s
        g = flat_top_gate(u, self.tau1, self.tau2, shape="tukey")
        wbar = cap_confidence(w, self.cap)
        wt = wbar * g
        if wt.sum() <= EPS:
            return m0
        if self.fusion == "wgm":
            return wgeomedian(X, wt, it=100, m0=m0)
        return np.sum(wt[:, None] * X, axis=0) / wt.sum()


TC_GWGM = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm", name="tc_gwgm")
FT_MEAN = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="mean", name="ft_mean")
ANISO_FT_WGM = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm", metric="mahal", name="aniso_ft_wgm")
ANISO_FT_MEAN = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="mean", metric="mahal", name="aniso_ft_mean")
CAPPED_TUKEY_WGM = FlatTopGated(tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", name="capped_tukey_wgm")
CAPPED_TUKEY_MEAN = FlatTopGated(tau1=0.0, tau2=3.5, cap=2.0, fusion="mean", name="capped_tukey_mean")
ANISO_MCD_TUKEY_WGM = StrictCoreAnisoGated(tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm")
ANISO_MCD_TUKEY_MEAN = StrictCoreAnisoGated(tau1=0.0, tau2=3.5, cap=2.0, fusion="mean")

BREAKDOWN_METHODS = {
    "conf_mean_log": conf_mean_logspace,
    "wgm_log": wgm_logspace,
    "coord_median": coord_median,
    "gwgm_orig_f64_b4": lambda X, w: gwgm_original(X, w, beta=4.0),
    "gwgm_orig_log_b4": lambda X, w: gwgm_orig_logspace(X, w, beta=4.0),
    "gwgm_orig_log_b1.5": lambda X, w: gwgm_orig_logspace(X, w, beta=1.5),
    "cgm_orig_f64_b4": lambda X, w: cgm_original(X, w, beta=4.0),
    "cgm_orig_log_b4": lambda X, w: cgm_orig_logspace(X, w, beta=4.0),
    "cgm_orig_log_b1.5": lambda X, w: cgm_orig_logspace(X, w, beta=1.5),
    "tc_gwgm": TC_GWGM,
    "ft_mean": FT_MEAN,
    "capped_tukey_wgm": CAPPED_TUKEY_WGM,
    "capped_tukey_mean": CAPPED_TUKEY_MEAN,
    "aniso_mcd_tukey_wgm": ANISO_MCD_TUKEY_WGM,
}


# ---------------------------------------------------------------------------
# PART 1: Corrected Breakdown Experiment (Reviewer 2 Counterexample + N=15,k=7)
# ---------------------------------------------------------------------------
def _worker_bd(args):
    N, k, D, log10_mult, n_trials, seed = args
    rng = np.random.RandomState(seed)
    mult = float(10.0 ** log10_mult)
    errs = {m: [] for m in BREAKDOWN_METHODS}
    for _ in range(n_trials):
        X = rng.randn(N, 3) * 0.02
        w = rng.uniform(0.8, 1.2, size=N)
        X[:k] = np.array([D, 0.0, 0.0]) + rng.randn(k, 3) * 0.005
        w[:k] = mult
        for m, fn in BREAKDOWN_METHODS.items():
            try:
                est = fn(X, w)
                e = float(np.linalg.norm(est))
            except Exception:
                e = float("nan")
            errs[m].append(e)
    summary = {}
    for m, v in errs.items():
        arr = np.asarray(v, float)
        summary[m] = {
            "median": float(np.nanmedian(arr)),
            "p95": float(np.nanpercentile(arr, 95)),
            "max": float(np.nanmax(arr)),
            "captured_frac": float(np.nanmean(arr > 0.5 * D)),
        }
    return (N, k, D, log10_mult, summary)


def run_part1_breakdown():
    print("[Job6b] Part 1: Corrected Reviewer 2 Breakdown Sweep (float64 + exact log-space)...", flush=True)
    mults = [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 300]
    tasks = []
    # Setting 1A: Reviewer 2 exact counterexample (N=5, k=1) across D in {0.5, 1, 2, 5, 10, 50}
    for di, D in enumerate([0.5, 1.0, 2.0, 5.0, 10.0, 50.0]):
        for mi, lm in enumerate(mults):
            tasks.append((5, 1, D, lm, 150, 10000 + di * 100 + mi))
    # Setting 1B: Near-50% breakdown (N=15, k=7, eps=46.7%) at moderate distances D in {0.5, 1, 2, 5}
    for di, D in enumerate([0.5, 1.0, 2.0, 5.0]):
        for mi, lm in enumerate([0, 1, 2, 5, 10, 50, 100, 300]):
            tasks.append((15, 7, D, lm, 150, 20000 + di * 100 + mi))

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        rows = list(ex.map(_worker_bd, tasks))

    res = {"N5_k1": {}, "N15_k7": {}}
    for (N, k, D, lm, summ) in rows:
        top = f"N{N}_k{k}"
        dk = f"D={D}"
        res[top].setdefault(dk, {})[f"1e{lm}"] = summ

    # Compute capture threshold summary table for N=5, k=1
    capture_summary = {}
    for D in [0.5, 1.0, 2.0, 5.0, 10.0, 50.0]:
        dk = f"D={D}"
        capture_summary[dk] = {}
        for m in BREAKDOWN_METHODS:
            first_cap = None
            max_med = 0.0
            for lm in mults:
                d_entry = res["N5_k1"][dk][f"1e{lm}"][m]
                max_med = max(max_med, d_entry["median"])
                if first_cap is None and d_entry["captured_frac"] >= 0.5:
                    first_cap = f"1e{lm}"
            capture_summary[dk][m] = {
                "first_captured_mult": first_cap or "NEVER (<=1e300)",
                "max_median_err": float(max_med),
            }
    res["N5_k1_capture_summary"] = capture_summary

    # Plot Reviewer 2 counterexample at D=0.5, D=1.0, D=2.0
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    for ax, D in zip(axes, [0.5, 1.0, 2.0]):
        dk = f"D={D}"
        for m, lbl, sty in [
            ("wgm_log", "WGM (DUSt3R L1)", ":"),
            ("gwgm_orig_f64_b4", "Orig GWGM (f64, b=4)", "--"),
            ("gwgm_orig_log_b4", "Orig GWGM (log, b=4)", "-."),
            ("gwgm_orig_log_b1.5", "Orig GWGM (log, b=1.5)", "-."),
            ("cgm_orig_log_b1.5", "Orig CGM (log, b=1.5)", ":"),
            ("tc_gwgm", "TC-GWGM (Ours)", "-"),
            ("ft_mean", "FT-Mean (Ours)", "-"),
            ("capped_tukey_wgm", "Capped Tukey-WGM (Ours)", "-"),
        ]:
            ys = [max(res["N5_k1"][dk][f"1e{lm}"][m]["median"], 1e-4) for lm in mults]
            lw = 2.6 if "Ours" in lbl else 1.5
            ax.plot(mults, ys, sty, label=lbl, linewidth=lw, marker="o", markersize=3.5)
        ax.axhline(D, color="black", linestyle=":", alpha=0.4, label=f"Outlier D={D}m")
        ax.set_yscale("log")
        ax.set_xlabel("Adversarial Confidence Multiplier (log10)")
        ax.set_ylabel("Median 3D Error (m, log)")
        ax.set_title(f"Reviewer 2 Counterexample (N=5, k=1, D={D}m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_breakdown_r2_fixed.png", bbox_inches="tight")
    plt.savefig(f"{OUT_DIR}/fig_breakdown_r2_fixed.pdf", bbox_inches="tight")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# PART 2A: Root-Cause Dissection of Old Fig. 2 (D=0.6, eps=35%, ratio=1..20)
# ---------------------------------------------------------------------------
def _worker_diag_old_fig2(args):
    ratio, n_trials, seed = args
    rng = np.random.RandomState(seed)
    N = 16
    k = int(round(0.35 * N))  # 6 outliers
    th = np.deg2rad(35.0)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    R = Rz @ Ry
    sig = np.array([0.02 * ratio, 0.02, 0.02])
    D = 0.6

    anchor_shifts, s_vals, s_in_vals, u_out_meds = [], [], [], []
    frac_out_g_gt05, out_wt_shares = [], []
    mahal_core_out_fracs, u_mahal_out_meds = [], []

    for _ in range(n_trials):
        X = (rng.randn(N, 3) * sig[None, :]) @ R.T
        w = 1.0 / (0.01 + np.linalg.norm(X, axis=1))
        inliers = X[k:].copy()
        s_in = float(np.median(np.linalg.norm(inliers - wgeomedian(inliers), axis=1)))
        out_dir = R @ np.array([1.0, 0.3, 0.2])
        out_dir /= np.linalg.norm(out_dir)
        X[:k] = out_dir * D + rng.randn(k, 3) * 0.02
        w[:k] = np.median(w) * 3.0

        m0 = wgeomedian(X, np.ones(N), it=80)
        r0 = np.linalg.norm(X - m0[None, :], axis=1)
        s = max(float(np.median(r0)), 1e-12)
        u = r0 / s
        g = flat_top_gate(u, 2.0, 3.5, "tukey")
        wbar = cap_confidence(w, 3.0)
        wt = wbar * g

        anchor_shifts.append(float(np.linalg.norm(m0)))
        s_vals.append(s)
        s_in_vals.append(s_in)
        u_out_meds.append(float(np.median(u[:k])))
        frac_out_g_gt05.append(float(np.mean(g[:k] > 0.5)))
        out_wt_shares.append(float(wt[:k].sum() / max(wt.sum(), EPS)))

        # Check old Mahalanobis core contamination (r0 <= 3.5 * s)
        core = r0 <= 3.5 * s
        mahal_core_out_fracs.append(float(np.mean(core[:k])))
        if core.sum() >= 4:
            Y = X[core]
            Z = Y - wgeomedian(Y)
            C = (Z.T @ Z) / max(len(Y) - 1, 1)
            iso = float(np.trace(C)) / 3.0
            C = 0.9 * C + 0.1 * iso * np.eye(3)
            ev, V = np.linalg.eigh(C)
            ev = np.maximum(ev, 1e-6 * max(float(ev.max()), EPS))
            Ci = (V * (1.0 / ev)) @ V.T
            diff = X - m0[None, :]
            dm = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", diff, Ci, diff), 0.0))
            u_m = dm / max(float(np.median(dm)), 1e-12)
            u_mahal_out_meds.append(float(np.median(u_m[:k])))

    return {
        "ratio": ratio,
        "sigma_ray": 0.02 * ratio,
        "D_over_sigma_ray": D / (0.02 * ratio),
        "anchor_shift_med": float(np.median(anchor_shifts)),
        "scale_s_med": float(np.median(s_vals)),
        "scale_inflation_med": float(np.median(np.array(s_vals) / np.maximum(s_in_vals, 1e-12))),
        "u_out_euclid_med": float(np.median(u_out_meds)),
        "frac_outliers_g_gt_0.5": float(np.mean(frac_out_g_gt05)),
        "outlier_weight_share_mean": float(np.mean(out_wt_shares)),
        "frac_trials_outliers_outvote_inliers": float(np.mean(np.array(out_wt_shares) > 0.5)),
        "old_mahal_core_outlier_inclusion": float(np.mean(mahal_core_out_fracs)),
        "u_out_old_mahal_med": float(np.median(u_mahal_out_meds)) if u_mahal_out_meds else None,
    }


# ---------------------------------------------------------------------------
# PART 2B & 2C: Clean Well-Separated Sweep + Honest Held-Out 5-Regime Comparison
# ---------------------------------------------------------------------------
FIG2_METHODS = {
    "conf_mean": conf_mean,
    "coord_median": coord_median,
    "unweighted_gm": geomedian,
    "gwgm_orig_b4": lambda X, w: gwgm_original(X, w, beta=4.0),
    "gwgm_orig_b1.5": lambda X, w: gwgm_original(X, w, beta=1.5),
    "tc_gwgm": TC_GWGM,
    "ft_mean": FT_MEAN,
    "aniso_ft_wgm": ANISO_FT_WGM,
    "aniso_ft_mean": ANISO_FT_MEAN,
    "capped_tukey_wgm": CAPPED_TUKEY_WGM,
    "capped_tukey_mean": CAPPED_TUKEY_MEAN,
    "aniso_mcd_tukey_wgm": ANISO_MCD_TUKEY_WGM,
    "aniso_mcd_tukey_mean": ANISO_MCD_TUKEY_MEAN,
}


def _worker_aniso_eval(args):
    tag, angle_deg, ratio, eps, D_mode, N, n_trials, seed = args
    rng = np.random.RandomState(seed)
    th = np.deg2rad(angle_deg)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    R = Rz @ Ry
    sig_perp = 0.02
    sig_ray = sig_perp * ratio
    sig = np.array([sig_ray, sig_perp, sig_perp])
    k = int(round(eps * N))
    if D_mode == "fixed_0.6":
        D = 0.6
    elif D_mode == "sep_6sigma":
        D = max(0.5, 6.0 * sig_ray)
    elif D_mode == "sep_4sigma":
        D = max(0.5, 4.0 * sig_ray)
    elif D_mode == "off_ray_6sigma":
        D = max(0.5, 6.0 * sig_ray)
    else:
        D = float(D_mode)

    errs = {m: [] for m in FIG2_METHODS}
    for _ in range(n_trials):
        X = (rng.randn(N, 3) * sig[None, :]) @ R.T
        w = 1.0 / (0.01 + np.linalg.norm(X, axis=1))
        if k > 0:
            if D_mode == "off_ray_6sigma":
                out_dir = R @ np.array([0.2, 1.0, 0.3])
            else:
                out_dir = R @ np.array([1.0, 0.3, 0.2])
            out_dir /= np.linalg.norm(out_dir)
            X[:k] = out_dir * D + rng.randn(k, 3) * 0.02
            w[:k] = np.median(w) * 3.0
        for m, fn in FIG2_METHODS.items():
            est = fn(X, w)
            errs[m].append(float(np.linalg.norm(est)))
    return (
        tag,
        angle_deg,
        ratio,
        eps,
        D,
        {
            m: {
                "median": float(np.median(v)),
                "mean": float(np.mean(v)),
                "p90": float(np.percentile(v, 90)),
            }
            for m, v in errs.items()
        },
    )


def run_part2_fig2_diagnosis():
    print("[Job6b] Part 2A: Root-cause dissection of old Fig. 2 (D=0.6, eps=35%)...", flush=True)
    ratios = [1.0, 2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 20.0]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        diag_rows = list(ex.map(_worker_diag_old_fig2, [(r, 400, 30000 + i) for i, r in enumerate(ratios)]))

    print("[Job6b] Part 2B & 2C: Clean well-separated SO(3) sweeps + held-out 5-regime honest benchmark...", flush=True)
    angles = [0, 5, 10, 15, 22.5, 30, 37.5, 45]
    tasks = []
    # Well-separated rotation sweeps (D = 6 * sigma_ray, ratio=10) at eps=20% and eps=35%
    for i, a in enumerate(angles):
        tasks.append(("rot_sep6s_eps20", a, 10.0, 0.20, "sep_6sigma", 16, 600, 40000 + i))
        tasks.append(("rot_sep6s_eps35", a, 10.0, 0.35, "sep_6sigma", 16, 600, 41000 + i))
    # Well-separated anisotropy sweeps (D = 6 * sigma_ray, angle=35) at eps=20% and eps=35%
    for i, r in enumerate(ratios):
        tasks.append(("aniso_sep6s_eps20", 35.0, r, 0.20, "sep_6sigma", 16, 600, 42000 + i))
        tasks.append(("aniso_sep6s_eps35", 35.0, r, 0.35, "sep_6sigma", 16, 600, 43000 + i))

    # Held-out 5-regime honest comparison (seed = 90000+, 1000 trials each!)
    heldout_specs = [
        ("R1_clean_iso", 0.0, 1.0, 0.0, "sep_6sigma", 16, 1000, 90001),
        ("R2_clean_aniso_r10", 35.0, 10.0, 0.0, "sep_6sigma", 16, 1000, 90002),
        ("R3_wellsep_6s_eps20_r10", 35.0, 10.0, 0.20, "sep_6sigma", 16, 1000, 90003),
        ("R4_wellsep_6s_eps35_r10", 35.0, 10.0, 0.35, "sep_6sigma", 16, 1000, 90004),
        ("R5_overlap_3s_eps35_r10_oldfig2", 35.0, 10.0, 0.35, "fixed_0.6", 16, 1000, 90005),
        ("R6_modsep_4s_eps35_r10", 35.0, 10.0, 0.35, "sep_4sigma", 16, 1000, 90006),
    ]
    tasks.extend(heldout_specs)

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        eval_rows = list(ex.map(_worker_aniso_eval, tasks))

    sweeps = {}
    heldout = {}
    for (tag, a, r, eps, D, d) in eval_rows:
        if tag.startswith("R"):
            heldout[tag] = {"angle": a, "ratio": r, "eps": eps, "D": D, "metrics": d}
        else:
            sweeps.setdefault(tag, {})[str(a if "rot" in tag else r)] = {"angle": a, "ratio": r, "eps": eps, "D": D, "metrics": d}

    # Plot well-separated rotation & anisotropy comparison
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=200)
    plot_methods = [
        ("coord_median", "Coord Median (non-SO(3))", "--"),
        ("gwgm_orig_b4", "Orig GWGM (b=4)", "-."),
        ("tc_gwgm", "TC-GWGM (flat-top, cap=3)", ":"),
        ("ft_mean", "FT-Mean (flat-top, cap=3)", ":"),
        ("capped_tukey_mean", "Capped Tukey-Mean (cap=2)", "-"),
        ("aniso_mcd_tukey_mean", "Aniso-MCD-Tukey-Mean (cap=2)", "-"),
    ]
    for row_i, eps_tag in enumerate(["eps20", "eps35"]):
        ax_r = axes[row_i, 0]
        ax_a = axes[row_i, 1]
        for m, lbl, sty in plot_methods:
            lw = 2.4 if "Tukey" in lbl else 1.5
            ax_r.plot(angles, [sweeps[f"rot_sep6s_{eps_tag}"][str(a)]["metrics"][m]["median"] for a in angles], sty, label=lbl, linewidth=lw, marker="o", markersize=3.5)
            ax_a.plot(ratios, [sweeps[f"aniso_sep6s_{eps_tag}"][str(r)]["metrics"][m]["median"] for r in ratios], sty, label=lbl, linewidth=lw, marker="s", markersize=3.5)
        ax_r.set_xlabel("3D Frame Rotation Angle (deg)")
        ax_r.set_ylabel("Median 3D Error (m)")
        ax_r.set_title(f"Well-Separated (D=6*sigma_ray) Rotation Sweep ({eps_tag}, ratio=10)")
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(fontsize=7.5)
        ax_a.set_xlabel("Oblique-Ray Anisotropy Ratio (sigma_ray / sigma_perp)")
        ax_a.set_ylabel("Median 3D Error (m)")
        ax_a.set_title(f"Well-Separated (D=6*sigma_ray) Anisotropy Sweep ({eps_tag}, angle=35)")
        ax_a.grid(True, alpha=0.3)
        ax_a.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig2_diagnosis_clean.png", bbox_inches="tight")
    plt.savefig(f"{OUT_DIR}/fig2_diagnosis_clean.pdf", bbox_inches="tight")
    plt.close(fig)

    return {
        "old_fig2_root_cause_dissection": diag_rows,
        "well_separated_sweeps": sweeps,
        "heldout_honest_comparison": heldout,
    }


def main():
    t0 = time.time()
    print(f"[Job6b] Starting corrected breakdown & Fig. 2 diagnosis on {N_WORKERS} CPU cores", flush=True)
    res = {}
    res["part1_breakdown"] = run_part1_breakdown()
    save_json(f"{OUT_DIR}/results_job6b_theory_fix.json", res)

    res["part2_fig2_diagnosis"] = run_part2_fig2_diagnosis()
    save_json(f"{OUT_DIR}/results_job6b_theory_fix.json", res)

    # Save flat CSV summary of held-out comparison + breakdown capture summary
    rows = []
    for dk, md in res["part1_breakdown"]["N5_k1_capture_summary"].items():
        for m, v in md.items():
            rows.append({"section": "breakdown_N5_k1", "setting": dk, "method": m, **v})
    for rname, rd in res["part2_fig2_diagnosis"]["heldout_honest_comparison"].items():
        for m, mv in rd["metrics"].items():
            rows.append({"section": "heldout_aniso", "setting": rname, "method": m, **mv})
    save_summary_csv(f"{OUT_DIR}/summary_job6b_theory_fix.csv", rows)

    print(f"\n[Job6b] DONE in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
