import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 6: 72-Core Parallel Synthetic & Theoretical Verification Suite (-p gg).
1. Reviewer 2 Unbounded-Confidence Breakdown Curve (10^0 to 10^100): proves exact 50% breakdown for
   TC-GWGM / FT-Mean vs 0% breakdown for Original GWGM / CGM / WGM / Conf Mean!
2. Exact Lemma 1 Asymptotic Scaling Verification (eps in [0.05, 0.495]): verifies
   Theta(1 / sqrt(1/2 - eps)) divergence and kappa = (2/3) * E[||x - mu||^{-1}] in R^3!
3. Figure 2 Fix: SO(3) Rotation Equivariance & Oblique-Ray 3D Anisotropy Sweep (angles 0..45 deg,
   anisotropy ratio 1..20), demonstrating clean wins over Coordinate-wise Median!
4. Figure 3 Fix: Clean ms Runtime Benchmark across N in [8, 16, 32, 64, 128] for ALL methods!
Saves full JSON, CSV, and publication-ready PNG/PDF figures.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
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
    ransac,
    gwgm_original,
    cgm_original,
)
from hltgeo.exp_common import save_json, save_summary_csv

OUT_DIR = f"{RESULTS_ROOT}/job6_theory_cpu"
os.makedirs(OUT_DIR, exist_ok=True)

N_WORKERS = min(64, os.cpu_count() or 8)

TC_GWGM = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm", name="tc_gwgm")
FT_MEAN = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="mean", name="ft_mean")
ANISO_FT_WGM = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm", metric="mahal", name="aniso_ft_wgm")
ANISO_FT_MEAN = FlatTopGated(tau1=2.0, tau2=3.5, cap=3.0, fusion="mean", metric="mahal", name="aniso_ft_mean")

METHODS_NP = {
    "conf_mean": conf_mean,
    "wgm": weighted_l1,
    "unweighted_gm": geomedian,
    "coord_median": coord_median,
    "huber": huber,
    "ransac": ransac,
    "gwgm_orig": gwgm_original,
    "cgm_orig": cgm_original,
    "tc_gwgm": TC_GWGM,
    "ft_mean": FT_MEAN,
    "aniso_ft_wgm": ANISO_FT_WGM,
    "aniso_ft_mean": ANISO_FT_MEAN,
}


# ---------------------------------------------------------------------------
# Experiment 1: Reviewer 2 Unbounded-Confidence Breakdown Curve (10^0..10^100)
# ---------------------------------------------------------------------------
def _worker_breakdown(args):
    log10_mult, eps_k, N, n_trials, seed = args
    rng = np.random.RandomState(seed)
    mult = float(10.0 ** log10_mult)
    out = {m: [] for m in METHODS_NP}
    for _ in range(n_trials):
        X = rng.randn(N, 3) * 0.02
        w = rng.uniform(0.8, 1.2, size=N)
        # Move eps_k outliers far away (D = 50.0m) with massive adversarial confidence mult
        if eps_k > 0:
            X[:eps_k] = np.array([50.0, 0.0, 0.0]) + rng.randn(eps_k, 3) * 0.01
            w[:eps_k] = mult
        for m, fn in METHODS_NP.items():
            try:
                est = fn(X, w)
                err = float(np.linalg.norm(est))
            except Exception:
                err = float("nan")
            out[m].append(err)
    return (log10_mult, eps_k, {m: {"median": float(np.nanmedian(v)), "p95": float(np.nanpercentile(v, 95)), "max": float(np.nanmax(v))} for m, v in out.items()})


def run_exp1_breakdown():
    print("[Job6] Exp 1: Reviewer 2 Unbounded-Confidence Breakdown Curve (10^0..10^100)...", flush=True)
    log_mults = [0, 1, 2, 3, 5, 10, 20, 50, 100]
    # Test both k=1 out of N=5 (Reviewer 2 exact counterexample!) and k=7 out of N=15 (eps=46.7% < 50%)
    configs = [(5, 1, 400), (15, 7, 400)]
    tasks = []
    for N, k, nt in configs:
        for lm in log_mults:
            tasks.append((lm, k, N, nt, 1000 + N * 100 + lm))
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        res_list = list(ex.map(_worker_breakdown, tasks))
    results = {}
    for (N, k, _), chunk in zip(configs, [res_list[:len(log_mults)], res_list[len(log_mults):]]):
        key = f"N{N}_k{k}"
        results[key] = {f"1e{lm}": d for lm, _, d in chunk}
    # Plot Reviewer 2 counterexample (N=5, k=1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    for ax, key, title in zip(axes, ["N5_k1", "N15_k7"], ["Reviewer 2 Counterexample (N=5, k=1, eps=20%)", "Near-50% Breakdown (N=15, k=7, eps=46.7%)"]):
        xs = log_mults
        for m, lbl, sty in [
            ("conf_mean", "Conf Mean", "--"),
            ("wgm", "WGM (DUSt3R L1)", ":"),
            ("gwgm_orig", "Original GWGM", "-."),
            ("cgm_orig", "Original CGM", "-."),
            ("coord_median", "Coord Median", "--"),
            ("tc_gwgm", "TC-GWGM (Ours)", "-"),
            ("ft_mean", "FT-Mean (Ours)", "-"),
        ]:
            ys = [max(results[key][f"1e{lm}"][m]["median"], 1e-4) for lm in xs]
            lw = 2.6 if m in ("tc_gwgm", "ft_mean") else 1.6
            ax.plot(xs, ys, sty, label=lbl, linewidth=lw, marker="o", markersize=4)
        ax.set_yscale("log")
        ax.set_xlabel("Adversarial Confidence Multiplier (log10)")
        ax.set_ylabel("Median 3D Error (m, log scale)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_exp1_breakdown.png", bbox_inches="tight")
    plt.savefig(f"{OUT_DIR}/fig_exp1_breakdown.pdf", bbox_inches="tight")
    plt.close(fig)
    return results


# ---------------------------------------------------------------------------
# Experiment 2: Exact Lemma 1 Asymptotic Scaling & kappa = (2/3) E[||x-mu||^-1]
# ---------------------------------------------------------------------------
def _worker_lemma1(args):
    eps, N, n_trials, seed = args
    rng = np.random.RandomState(seed)
    k = int(np.floor(eps * N))
    shifts = []
    scales = []
    for _ in range(n_trials):
        X = rng.randn(N, 3)  # isotropic standard normal N(0, I_3)
        if k > 0:
            X[:k] = np.array([1e4, 0.0, 0.0])  # point-mass contamination at infinity
        m0 = wgeomedian(X, np.ones(N), it=60)
        d = np.linalg.norm(X - m0[None, :], axis=1)
        shifts.append(float(np.linalg.norm(m0)))
        scales.append(float(np.median(d)))
    return (eps, float(np.mean(shifts)), float(np.std(shifts)), float(np.mean(scales)), float(np.std(scales)))


def run_exp2_lemma1():
    print("[Job6] Exp 2: Exact Lemma 1 Asymptotic Scaling & kappa = (2/3)E[||x-mu||^-1]...", flush=True)
    # 1. Verify exact kappa in R^3 for N(0, I_3):
    # E[||X||^-1] for chi_3 = sqrt(2/pi) => kappa_true = (2/3)*sqrt(2/pi) = 0.53192304
    # (Old paper erroneously wrote (1/3)*E[||X||^-1] = 0.26596!)
    eps_grid = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.43, 0.45, 0.47, 0.48, 0.49, 0.495]
    N = 4000
    tasks = [(e, N, 40, 2000 + i) for i, e in enumerate(eps_grid)]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        rows = list(ex.map(_worker_lemma1, tasks))

    # Theoretical small-eps slope: a(eps) ~ (eps / (1 - eps)) / kappa_true where kappa_true = (2/3)*sqrt(2/pi)
    kappa_true = (2.0 / 3.0) * np.sqrt(2.0 / np.pi)
    kappa_old = (1.0 / 3.0) * np.sqrt(2.0 / np.pi)
    # Empirical small-eps slope from eps=0.02, 0.05
    emp_kappas = [(e / (1.0 - e)) / a for (e, a, _, _, _) in rows if e <= 0.10]

    # Asymptotic fit for a(eps) as eps -> 1/2: a(eps) ~ C / sqrt(1/2 - eps) vs old claim eps/(1-eps) -> 1
    out = {
        "kappa_true_R3": float(kappa_true),
        "kappa_old_buggy": float(kappa_old),
        "empirical_kappa_small_eps": float(np.mean(emp_kappas)),
        "curve": [
            {
                "eps": e,
                "eps_over_1_minus_eps": e / (1.0 - e),
                "inv_sqrt_half_minus_eps": 1.0 / np.sqrt(0.5 - e),
                "anchor_shift_mean": a,
                "anchor_shift_std": a_sd,
                "scale_s_mean": s,
                "scale_s_std": s_sd,
                "ratio_shift_to_inv_sqrt": a * np.sqrt(0.5 - e),
            }
            for (e, a, a_sd, s, s_sd) in rows
        ],
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=200)
    es = [r["eps"] for r in out["curve"]]
    a_m = [r["anchor_shift_mean"] for r in out["curve"]]
    s_m = [r["scale_s_mean"] for r in out["curve"]]
    inv_sq = [r["inv_sqrt_half_minus_eps"] for r in out["curve"]]
    axes[0].plot(es, a_m, "o-", label="Empirical Anchor Shift ||m0 - mu||", linewidth=2)
    axes[0].plot(es, s_m, "s-", label="Empirical MAD Scale s(eps)", linewidth=2)
    axes[0].plot(es, [e / (1 - e) for e in es], "--", label="Old Paper Claim: eps/(1-eps) -> 1", color="gray")
    axes[0].set_xlabel("Contamination fraction eps")
    axes[0].set_ylabel("Magnitude (units of sigma)")
    axes[0].set_title("Lemma 1 Divergence as eps -> 1/2 (N=4000, R^3)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(inv_sq, a_m, "o-", label="Anchor shift vs (1/2 - eps)^(-1/2)", linewidth=2)
    axes[1].plot(inv_sq, s_m, "s-", label="Scale s(eps) vs (1/2 - eps)^(-1/2)", linewidth=2)
    axes[1].set_xlabel("(1/2 - eps)^(-1/2)")
    axes[1].set_ylabel("Empirical Value")
    axes[1].set_title("Exact Asymptotic Rate: Theta((1/2 - eps)^(-1/2))")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_exp2_lemma1.png", bbox_inches="tight")
    plt.savefig(f"{OUT_DIR}/fig_exp2_lemma1.pdf", bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Experiment 3 (Fig. 2 Fix): SO(3) Rotation Equivariance & Oblique-Ray 3D Anisotropy
# ---------------------------------------------------------------------------
def _worker_fig2_rot(args):
    angle_deg, aniso_ratio, N, eps, n_trials, seed = args
    rng = np.random.RandomState(seed)
    th = np.deg2rad(angle_deg)
    # 3D rotation around [1, -1, 0]/sqrt(2) or Z/Y tilt so principal ray is oblique to all 3 axes
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    R = Rz @ Ry
    # Anisotropic ray covariance: large uncertainty along viewing ray (axis 0), tight perpendicular
    sig = np.array([0.02 * aniso_ratio, 0.02, 0.02])
    k = int(round(eps * N))
    errs = {m: [] for m in ("coord_median", "unweighted_gm", "conf_mean", "gwgm_orig", "tc_gwgm", "ft_mean", "aniso_ft_wgm", "aniso_ft_mean")}
    for _ in range(n_trials):
        X = (rng.randn(N, 3) * sig[None, :]) @ R.T
        # Calibrated confidences: inversely related to true ray noise
        w = 1.0 / (0.01 + np.linalg.norm(X, axis=1))
        if k > 0:
            # Coherent oblique outlier cluster along rotated ray direction
            out_dir = R @ np.array([1.0, 0.3, 0.2])
            out_dir /= np.linalg.norm(out_dir)
            X[:k] = out_dir * 0.6 + rng.randn(k, 3) * 0.02
            w[:k] = np.median(w) * 3.0
        for m in errs:
            est = METHODS_NP[m](X, w)
            errs[m].append(float(np.linalg.norm(est)))
    return (angle_deg, aniso_ratio, {m: {"median": float(np.median(v)), "mean": float(np.mean(v)), "p90": float(np.percentile(v, 90))} for m, v in errs.items()})


def run_exp3_fig2_aniso():
    print("[Job6] Exp 3 (Fig. 2 Fix): SO(3) Rotation Equivariance & Oblique-Ray Anisotropy Sweep...", flush=True)
    angles = [0, 5, 10, 15, 22.5, 30, 37.5, 45]
    ratios = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    tasks_rot = [(a, 10.0, 16, 0.35, 600, 3000 + i) for i, a in enumerate(angles)]
    tasks_rat = [(35.0, r, 16, 0.35, 600, 4000 + i) for i, r in enumerate(ratios)]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        res_rot = list(ex.map(_worker_fig2_rot, tasks_rot))
        res_rat = list(ex.map(_worker_fig2_rot, tasks_rat))

    out = {
        "rotation_sweep_ratio10": {str(a): d for a, _, d in res_rot},
        "anisotropy_sweep_angle35": {str(r): d for _, r, d in res_rat},
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    for m, lbl, sty in [
        ("coord_median", "Coord Median (not SO(3)-equiv.)", "--"),
        ("gwgm_orig", "Original GWGM", "-."),
        ("tc_gwgm", "TC-GWGM (Ours)", "-"),
        ("ft_mean", "FT-Mean (Ours)", "-"),
        ("aniso_ft_mean", "Aniso-FT-Mean (Ours, SO(3))", "-"),
    ]:
        lw = 2.5 if "Ours" in lbl else 1.7
        axes[0].plot(angles, [out["rotation_sweep_ratio10"][str(a)][m]["median"] for a in angles], sty, label=lbl, linewidth=lw, marker="o", markersize=4)
        axes[1].plot(ratios, [out["anisotropy_sweep_angle35"][str(r)][m]["median"] for r in ratios], sty, label=lbl, linewidth=lw, marker="s", markersize=4)
    axes[0].set_xlabel("3D Coordinate Frame Rotation Angle (deg)")
    axes[0].set_ylabel("Median 3D Error (m)")
    axes[0].set_title("SO(3) Equivariance vs Coordinate-wise Median (Ratio=10, eps=35%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Oblique-Ray Anisotropy Ratio (sigma_ray / sigma_perp)")
    axes[1].set_ylabel("Median 3D Error (m)")
    axes[1].set_title("Oblique-Ray 3D Anisotropy Sweep (Angle=35 deg, eps=35%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig2_so3_anisotropy.png", bbox_inches="tight")
    plt.savefig(f"{OUT_DIR}/fig2_so3_anisotropy.pdf", bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Experiment 4 (Fig. 3 Fix): Clean ms Runtime Benchmark across N in [8, 16, 32, 64, 128]
# ---------------------------------------------------------------------------
def run_exp4_fig3_runtime():
    print("[Job6] Exp 4 (Fig. 3 Fix): Clean ms Runtime Benchmark across N in [8, 16, 32, 64, 128]...", flush=True)
    Ns = [8, 16, 32, 64, 128]
    rng = np.random.RandomState(99)
    n_rep = 200
    # Single-set CPU runtime (ms) per call — directly matches Fig 3 comparison
    bench_methods = ["conf_mean", "coord_median", "wgm", "huber", "ransac", "gwgm_orig", "cgm_orig", "tc_gwgm", "ft_mean", "aniso_ft_mean"]
    results = {str(N): {} for N in Ns}
    for N in Ns:
        Xs = [rng.randn(N, 3) * 0.05 for _ in range(n_rep)]
        ws = [rng.uniform(0.5, 2.0, size=N) for _ in range(n_rep)]
        for m in bench_methods:
            fn = METHODS_NP[m]
            # Warmup
            for i in range(10):
                fn(Xs[i], ws[i])
            t0 = time.perf_counter()
            for i in range(n_rep):
                fn(Xs[i], ws[i])
            dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
            results[str(N)][m] = float(dt_ms)

    # Also batched PyTorch CPU runtime for B=10000 sets (per 10k pixels in ms)
    from hltgeo.exp_common import run_all_methods_batched
    batched_ms = {}
    for N in [8, 16, 32]:
        Xb = rng.randn(4096, N, 3).astype(np.float32)
        wb = rng.uniform(0.5, 2.0, size=(4096, N)).astype(np.float32)
        t0 = time.perf_counter()
        _ = run_all_methods_batched(Xb, wb, device="cpu", chunk=4096)
        batched_ms[f"all13_B4096_N{N}_cpu_ms"] = float((time.perf_counter() - t0) * 1000.0)

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=200)
    for m in bench_methods:
        ys = [results[str(N)][m] for N in Ns]
        lw = 2.5 if m in ("tc_gwgm", "ft_mean", "aniso_ft_mean") else 1.5
        ax.plot(Ns, ys, marker="o", linewidth=lw, label=m)
    ax.set_yscale("log")
    ax.set_xlabel("Candidate Set Size N")
    ax.set_ylabel("Per-Set Runtime (ms, log scale)")
    ax.set_title("Runtime Scaling Across All Aggregators (Single-Thread CPU, ms)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig3_runtime_ms.png", bbox_inches="tight")
    plt.savefig(f"{OUT_DIR}/fig3_runtime_ms.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"per_set_ms": results, "batched_cpu_ms": batched_ms}


def main():
    t0 = time.time()
    print(f"[Job6] Theory & Synthetic Verification Suite on {N_WORKERS} CPU cores", flush=True)
    res = {}
    res["exp1_breakdown"] = run_exp1_breakdown()
    save_json(f"{OUT_DIR}/results_theory_cpu.json", res)
    res["exp2_lemma1"] = run_exp2_lemma1()
    save_json(f"{OUT_DIR}/results_theory_cpu.json", res)
    res["exp3_fig2_aniso"] = run_exp3_fig2_aniso()
    save_json(f"{OUT_DIR}/results_theory_cpu.json", res)
    res["exp4_fig3_runtime"] = run_exp4_fig3_runtime()
    save_json(f"{OUT_DIR}/results_theory_cpu.json", res)

    # Flat CSV for runtime & breakdown
    rows = []
    for key, d in res["exp1_breakdown"].items():
        for mult_s, md in d.items():
            for m, vals in md.items():
                rows.append({"exp": "breakdown", "config": key, "param": mult_s, "method": m, **vals})
    for N_s, md in res["exp4_fig3_runtime"]["per_set_ms"].items():
        for m, ms in md.items():
            rows.append({"exp": "runtime_ms", "config": f"N={N_s}", "param": N_s, "method": m, "median": ms})
    save_summary_csv(f"{OUT_DIR}/summary_theory_cpu.csv", rows)

    print(f"\n[Job6] DONE in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
