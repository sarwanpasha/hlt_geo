#!/usr/bin/env python3
import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""job11_runtime_bench -- clean, reproducible runtime efficiency benchmark (replacement for Fig. 3).

Times the exact GPU-batched estimator implementations used in jobs 1-9
(exp_common.run_all_methods_batched + round2_common.strict_core_aniso_diag) on a GH200 GPU.

Protocol
  * Synthetic but realistic candidate sets: per pixel, N candidate 3D points drawn around a
    true point with anisotropic (viewing-ray elongated) noise, 20% gross outliers, and
    log-normal confidences. All Weiszfeld loops use fixed iteration counts, so runtime does
    not depend on the data values.
  * GPU: inputs already resident on the GPU (aggregation cost only; no H2D/D2H copies).
    torch.cuda.synchronize() before and after each timed call; 3 warmups + 10 timed repeats.
  * Full dense image = 512 x 384 = 196,608 pixels processed in one batched call.
  * CPU reference: same batched code on CPU, single thread (torch.set_num_threads(1)),
    M = 1,000 pixels, N = 10, 2 warmups + 10 repeats.
"""
import os, sys, json, time, csv, platform
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np
import torch

from hltgeo import exp_common as EC
from hltgeo import round2_common as RC

OUT = os.environ.get("JOB11_OUT", os.path.join(RESULTS_ROOT, "job11"))
os.makedirs(OUT, exist_ok=True)

H, W = 512, 384
FULL = H * W
NS = [5, 10, 20]
MS = [10000, FULL]
WARM, REPS = 3, 10

METHODS = {
    "conf_mean": lambda X, w: EC.batched_conf_mean(X, w),
    "wgm": lambda X, w: EC.batched_wgm_native(X, w),
    "unweighted_gm": lambda X, w: EC.batched_unweighted_gm(X, w),
    "coord_median": lambda X, w: EC.batched_coord_median(X, w),
    "huber": lambda X, w: EC.batched_huber(X, w),
    "ransac": lambda X, w: EC.batched_ransac(X, w),
    "gwgm_orig": lambda X, w: EC.batched_gwgm_orig(X, w),
    "cgm_orig": lambda X, w: EC.batched_cgm_orig(X, w),
    "tc_gwgm": lambda X, w: EC.batched_flat_top(X, w, tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm"),
    "ft_mean": lambda X, w: EC.batched_flat_top(X, w, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean"),
    "core_ft_mean": lambda X, w: EC.batched_core_flat_top(X, w, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean"),
    "aniso_ft_wgm": lambda X, w: EC.batched_aniso_flat_top(X, w, tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm"),
    "aniso_ft_mean": lambda X, w: EC.batched_aniso_flat_top(X, w, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean"),
}
for _m, _kw in RC.NEW_METHODS.items():
    METHODS[_m] = (lambda kw: (lambda X, w: RC.strict_core_aniso_diag(X, w, **kw)["est"]))(_kw)

OURS = {"aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean", "aniso_mcd_ft_wgm", "aniso_mcd_ft_mean"}


def make_data(M, N, seed=0):
    rng = np.random.RandomState(seed)
    center = rng.uniform(-1, 1, size=(M, 1, 3))
    center[..., 2] += 3.0
    # anisotropic noise elongated along z (viewing ray)
    noise = rng.randn(M, N, 3) * np.array([0.01, 0.01, 0.05])
    X = center + noise
    outl = rng.rand(M, N) < 0.2
    X = X + outl[..., None] * rng.randn(M, N, 3) * 0.5
    w = np.exp(rng.randn(M, N) * 0.7) * np.where(outl, 3.0, 1.0)  # some overconfident outliers
    return X.astype(np.float32), w.astype(np.float32)


def time_gpu(fn, X, w):
    with torch.no_grad():
        for _ in range(WARM):
            fn(X, w)
        torch.cuda.synchronize()
        ts = []
        for _ in range(REPS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(X, w)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    return np.array(ts)


def time_cpu(fn, X, w, warm=2, reps=REPS):
    with torch.no_grad():
        for _ in range(warm):
            fn(X, w)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn(X, w)
            torch.cuda.synchronize() if X.is_cuda else None
            ts.append(time.perf_counter() - t0)
    return np.array(ts)


def main():
    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    rows = []
    print(f"GPU: {gpu_name}; torch {torch.__version__}; host {os.environ.get("HLTGEO_HOST_LABEL", "gpu-node")}", flush=True)

    # ---------------- GPU ----------------
    for N in NS:
        for M in MS:
            Xn, wn = make_data(M, N, seed=N)
            X = torch.as_tensor(Xn, device="cuda")
            w = torch.as_tensor(wn, device="cuda").clamp_min(1e-8)
            for name, fn in METHODS.items():
                torch.cuda.reset_peak_memory_stats()
                try:
                    ts = time_gpu(fn, X, w)
                    err = ""
                except RuntimeError as e:
                    ts = None
                    err = str(e)[:200]
                    torch.cuda.empty_cache()
                r = {"device": "gpu", "method": name, "N": N, "M": M}
                if ts is not None:
                    mean = float(ts.mean()); std = float(ts.std(ddof=1))
                    r.update({
                        "mean_s": mean, "std_s": std, "median_s": float(np.median(ts)),
                        "ms_total": mean * 1e3,
                        "us_per_pixel": mean / M * 1e6,
                        "ms_per_full_512x384": mean / M * FULL * 1e3,
                        "mpix_per_s": M / mean / 1e6,
                        "peak_mem_MB": torch.cuda.max_memory_allocated() / 2**20,
                        "repeats": REPS, "error": "",
                    })
                else:
                    r.update({"error": err})
                rows.append(r)
                print(f"[GPU] N={N:2d} M={M:6d} {name:22s} " + (
                    f"{r['ms_total']:9.3f} ms total | {r['us_per_pixel']:8.4f} us/px | "
                    f"{r['ms_per_full_512x384']:9.3f} ms/full | {r['mpix_per_s']:7.2f} Mpix/s | std {r['std_s']*1e3:.3f} ms"
                    if ts is not None else f"ERROR {err}"), flush=True)
            del X, w
            torch.cuda.empty_cache()

    # ---------------- CPU single thread ----------------
    torch.set_num_threads(1)
    Mc, Nc = 1000, 10
    Xn, wn = make_data(Mc, Nc, seed=Nc)
    Xc = torch.as_tensor(Xn)
    wc = torch.as_tensor(wn).clamp_min(1e-8)
    for name, fn in METHODS.items():
        ts = time_cpu(fn, Xc, wc)
        mean = float(ts.mean()); std = float(ts.std(ddof=1))
        r = {"device": "cpu_1thread", "method": name, "N": Nc, "M": Mc,
             "mean_s": mean, "std_s": std, "median_s": float(np.median(ts)),
             "ms_total": mean * 1e3, "us_per_pixel": mean / Mc * 1e6,
             "ms_per_full_512x384": mean / Mc * FULL * 1e3,
             "mpix_per_s": Mc / mean / 1e6, "peak_mem_MB": None, "repeats": REPS, "error": ""}
        rows.append(r)
        print(f"[CPU1] N={Nc} M={Mc} {name:22s} {r['us_per_pixel']:10.3f} us/px | std {std/Mc*1e6:.3f}", flush=True)

    # ---------------- save ----------------
    cols = ["device", "method", "N", "M", "mean_s", "std_s", "median_s", "ms_total", "us_per_pixel",
            "ms_per_full_512x384", "mpix_per_s", "peak_mem_MB", "repeats", "error"]
    with open(os.path.join(OUT, "results_job11_runtime.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: r.get(c, "") for c in cols})

    summary = {
        "gpu": gpu_name, "torch": torch.__version__, "host": os.environ.get("HLTGEO_HOST_LABEL", "gpu-node"),
        "protocol": {"warmups_gpu": WARM, "repeats": REPS, "sync": "torch.cuda.synchronize before/after",
                     "inputs": "resident on device (no H2D/D2H)", "full_image": f"{H}x{W}={FULL}",
                     "cpu": "same batched torch code, torch.set_num_threads(1), M=1000, N=10"},
        "rows": rows,
    }
    with open(os.path.join(OUT, "summary_job11_runtime.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_figure(rows, gpu_name)
    print("DONE job11", flush=True)


LABELS = {
    "conf_mean": "Conf. mean", "wgm": "WGM (DUSt3R L1)", "unweighted_gm": "Unweighted GM",
    "coord_median": "Coord. median", "huber": "Huber", "ransac": "RANSAC",
    "gwgm_orig": "GWGM (orig.)", "cgm_orig": "CGM (orig.)", "tc_gwgm": "TC-GWGM",
    "ft_mean": "FT mean", "core_ft_mean": "Core-FT mean",
    "aniso_ft_wgm": "Aniso-FT WGM", "aniso_ft_mean": "Aniso-FT mean",
    "aniso_mcd_tukey_wgm": "Aniso-MCD Tukey WGM (ours)", "aniso_mcd_tukey_mean": "Aniso-MCD Tukey mean (ours)",
    "aniso_mcd_ft_wgm": "Aniso-MCD FT WGM (ours)", "aniso_mcd_ft_mean": "Aniso-MCD FT mean (ours)",
}


def make_figure(rows, gpu_name):
    plt = RC.set_large_fonts()
    plt.rcParams.update({"font.size": 17, "axes.titlesize": 20, "axes.labelsize": 19,
                         "xtick.labelsize": 16, "ytick.labelsize": 17, "legend.fontsize": 15})
    g = [r for r in rows if r["device"] == "gpu" and not r.get("error")]
    full = {(r["method"], r["N"]): r for r in g if r["M"] == FULL}
    methods = [m for m in METHODS if (m, 10) in full]
    order = sorted(methods, key=lambda m: full[(m, 10)]["ms_per_full_512x384"])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(24, 11), gridspec_kw={"width_ratios": [1.15, 1]})

    vals = [full[(m, 10)]["ms_per_full_512x384"] for m in order]
    errs = [full[(m, 10)]["std_s"] * 1e3 for m in order]
    cols = ["#c0392b" if m in OURS else ("#2c3e50" if m == "coord_median" else "#7f8c8d") for m in order]
    y = np.arange(len(order))
    axA.barh(y, vals, xerr=errs, color=cols, edgecolor="black", linewidth=0.8, capsize=4, height=0.72)
    axA.set_yticks(y)
    axA.set_yticklabels([LABELS.get(m, m) for m in order])
    axA.invert_yaxis()
    axA.set_xlabel("Time per full 512x384 pointmap (ms)")
    axA.set_title(f"(A) GPU aggregation time, N = 10 views\n({gpu_name}; mean $\\pm$ std, 10 repeats)")
    xmax = max(v + e for v, e in zip(vals, errs))
    axA.set_xlim(0, xmax * 1.22)
    for yi, (v, e) in enumerate(zip(vals, errs)):
        axA.text(v + e + xmax * 0.015, yi, f"{v:.2f}", va="center", ha="left", fontsize=16, fontweight="bold")
    axA.grid(axis="x", alpha=0.3)
    from matplotlib.patches import Patch
    axA.legend(handles=[Patch(facecolor="#c0392b", edgecolor="black", label="Ours (strict 50%-core aniso.)"),
                        Patch(facecolor="#2c3e50", edgecolor="black", label="Coordinate-wise median"),
                        Patch(facecolor="#7f8c8d", edgecolor="black", label="Other baselines")],
               loc="lower right", framealpha=0.95)

    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p", "8", "d", "H", "1", "2"]
    for i, m in enumerate(methods):
        xs = [N for N in NS if (m, N) in full]
        ys = [full[(m, N)]["ms_per_full_512x384"] for N in xs]
        ours = m in OURS
        axB.plot(xs, ys, marker=markers[i % len(markers)], markersize=11 if ours else 9,
                 linewidth=3.4 if ours else 2.0, linestyle="-" if ours else "--",
                 color="#c0392b" if ours else None, alpha=1.0 if ours else 0.85,
                 label=LABELS.get(m, m), zorder=3 if ours else 2)
    axB.set_xticks(NS)
    axB.set_xlabel("Candidate views per pixel, N")
    axB.set_ylabel("Time per full 512x384 pointmap (ms)")
    axB.set_title("(B) Scaling with number of views\n(full 512x384 dense pointmap, GPU)")
    axB.set_yscale("log")
    axB.grid(alpha=0.3, which="both")
    axB.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=14, framealpha=0.95)

    fig.tight_layout()
    RC.save_fig(fig, os.path.join(OUT, "fig_job11_efficiency"))


if __name__ == "__main__":
    main()
