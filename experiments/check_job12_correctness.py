#!/usr/bin/env python3
import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""job12 correctness gate: fast (closed-form eigh3) vs original (cusolver eigh) anisotropic estimators on GPU.

Data: (a) job11 synthetic make_data, N in {5,10,20}, full image M=196608 (original run in chunks of 10000,
      which does not change its math), plus a high-outlier variant (50% gross outliers);
      (b) real cached MASt3R candidate sets from job1 (7-Scenes chess) and job2 (TUM fr3 walking_xyz).
Reports abs/rel differences of final estimates, gate values, and downstream-style accuracy metrics
(median / mean / P90 error to GT, gross-outlier rate) for old vs fast.
"""
import os, sys, json
os.environ.setdefault("JOB11_OUT", os.path.join(RESULTS_ROOT, "job12"))
import numpy as np
import torch

from experiments import run_job11_runtime_bench as J
from hltgeo import exp_common as EC, round2_common as RC
from hltgeo import fast_aniso as FA
from hltgeo.fast_eigh import eigh3

OUT = os.environ["JOB11_OUT"]
ROOT = HLTGEO_ROOT
CH = 10000
torch.backends.cuda.matmul.allow_tf32 = False

OLD = {m: J.METHODS[m] for m in J.METHODS if m.startswith("aniso")}
FAST = {}
for m in ["aniso_ft_wgm", "aniso_ft_mean"]:
    fu = "wgm" if m.endswith("wgm") else "mean"
    FAST[m] = (lambda fu: lambda X, w, mask=None: FA.batched_aniso_flat_top_fast(X, w, mask=mask, tau1=2.0, tau2=3.5, cap=3.0, fusion=fu))(fu)
for m, kw in RC.NEW_METHODS.items():
    FAST[m] = (lambda kw: lambda X, w, mask=None: FA.strict_core_aniso_diag_fast(X, w, mask=mask, **kw)["est"])(kw)
OLD_MASK = {
    "aniso_ft_wgm": lambda X, w, mask=None: EC.batched_aniso_flat_top(X, w, mask=mask, tau1=2.0, tau2=3.5, cap=3.0, fusion="wgm"),
    "aniso_ft_mean": lambda X, w, mask=None: EC.batched_aniso_flat_top(X, w, mask=mask, tau1=2.0, tau2=3.5, cap=3.0, fusion="mean"),
}
for m, kw in RC.NEW_METHODS.items():
    OLD_MASK[m] = (lambda kw: lambda X, w, mask=None: RC.strict_core_aniso_diag(X, w, mask=mask, **kw)["est"])(kw)

def chunked(fn, ch=CH):
    def g(X, w, mask=None):
        outs = []
        for i in range(0, X.shape[0], ch):
            outs.append(fn(X[i:i+ch], w[i:i+ch], None if mask is None else mask[i:i+ch]))
        return torch.cat(outs, 0)
    return g

def metrics(est, gt):
    e = np.linalg.norm(est - gt, axis=1)
    return {"median": float(np.median(e)), "mean": float(np.mean(e)), "p90": float(np.percentile(e, 90)),
            "gross_rate_pct": float(100.0 * np.mean(e > 0.5))}

def compare(tag, X, w, mask, gt, results):
    for m in FAST:
        with torch.no_grad():
            a = chunked(OLD_MASK[m])(X, w, mask).double().cpu().numpy()
            b = FAST[m](X, w, mask).double().cpu().numpy()
        d = np.linalg.norm(a - b, axis=1)
        scale = np.linalg.norm(a, axis=1)
        rel = d / np.maximum(scale, 1e-12)
        r = {"dataset": tag, "method": m, "M": int(X.shape[0]), "N": int(X.shape[1]),
             "max_abs_diff": float(d.max()), "median_abs_diff": float(np.median(d)), "p99_abs_diff": float(np.percentile(d, 99)),
             "max_rel_diff": float(rel.max()), "median_rel_diff": float(np.median(rel)),
             "n_diff_gt_1e-4": int((d > 1e-4).sum()), "n_diff_gt_1e-3": int((d > 1e-3).sum()),
             "n_nan_fast": int(np.isnan(b).sum()), "n_nan_old": int(np.isnan(a).sum()),
             "frac_bitwise_equal": float(np.mean(np.all(a == b, axis=1)))}
        if gt is not None:
            mo, mf = metrics(a, gt), metrics(b, gt)
            r["metrics_old"] = mo; r["metrics_fast"] = mf
            r["metrics_max_abs_change"] = float(max(abs(mo[k] - mf[k]) for k in mo))
        results.append(r)
        print(f"{tag:34s} {m:22s} maxabs {r['max_abs_diff']:.3e} medabs {r['median_abs_diff']:.3e} maxrel {r['max_rel_diff']:.3e} "
              f"n>1e-4 {r['n_diff_gt_1e-4']} bitwise {r['frac_bitwise_equal']:.4f}" +
              (f" | metrics old {r['metrics_old']} fast {r['metrics_fast']}" if gt is not None else ""), flush=True)

def main():
    results = []
    dev = "cuda"
    # eigh-level check on covariances from data: compare eigenvalues
    # (a) synthetic
    for N in [5, 10, 20]:
        Xn, wn = J.make_data(J.FULL, N, seed=N)
        X = torch.as_tensor(Xn, device=dev); w = torch.as_tensor(wn, device=dev).clamp_min(1e-8)
        compare(f"synthetic_job11_N{N}", X, w, None, None, results)
        # synthetic with GT: true point is recoverable only approximately; use center? make_data doesn't return GT.
    # high outlier synthetic (50%) with known GT
    rng = np.random.RandomState(123)
    for N in [10]:
        M = J.FULL
        center = rng.uniform(-1, 1, size=(M, 1, 3)); center[..., 2] += 3.0
        Xs = center + rng.randn(M, N, 3) * np.array([0.01, 0.01, 0.05])
        outl = rng.rand(M, N) < 0.5
        Xs = Xs + outl[..., None] * rng.randn(M, N, 3) * 0.5
        ws = np.exp(rng.randn(M, N) * 0.7) * np.where(outl, 3.0, 1.0)
        X = torch.as_tensor(Xs.astype(np.float32), device=dev); w = torch.as_tensor(ws.astype(np.float32), device=dev).clamp_min(1e-8)
        compare("synthetic_50pct_outliers_N10", X, w, None, center[:, 0, :].astype(np.float64), results)
    # degenerate-ish: duplicated candidates (repeated eigenvalues likely)
    Xn, wn = J.make_data(J.FULL, 10, seed=7)
    Xn[:, 5:] = Xn[:, :5]
    X = torch.as_tensor(Xn, device=dev); w = torch.as_tensor(wn, device=dev).clamp_min(1e-8)
    compare("synthetic_duplicated_views_N10", X, w, None, None, results)

    # (b) real cached candidate sets
    caches = [("real_7scenes_chess_mast3r", f"{RESULTS_ROOT}/job1_7scenes_wb/cache_mast3r_chess_s20.npz"),
              ("real_tum_walking_xyz_mast3r", f"{RESULTS_ROOT}/job2_tum_hard/cache_mast3r_rgbd_dataset_freiburg3_walking_xyz.npz"),
              ("real_7scenes_stairs_mast3r", f"{RESULTS_ROOT}/job1_7scenes_wb/cache_mast3r_stairs_s20.npz")]
    for tag, path in caches:
        if not os.path.exists(path):
            print("missing", path); continue
        z = np.load(path)
        X = torch.as_tensor(z["X"].astype(np.float32), device=dev)
        w = torch.as_tensor(z["w"].astype(np.float32), device=dev).clamp_min(1e-8)
        mask = torch.as_tensor(z["mask"], device=dev) if "mask" in z.files else None
        gt = z["gt"].astype(np.float64) if "gt" in z.files else None
        compare(tag + ("_masked" if mask is not None else ""), X, w, mask, gt, results)

    # eigenvalue agreement of analytic solver vs cusolver on random SPD + covariances
    torch.manual_seed(0)
    G = torch.randn(100000, 3, 6, device=dev); C = G @ G.transpose(-1, -2)
    # cusolver batched eigvalsh rejects batches of ~100k 3x3 matrices -> evaluate it in chunks of 10000
    ev_t = torch.cat([torch.linalg.eigvalsh(C[i:i + CH]) for i in range(0, C.shape[0], CH)], 0); ev_f = eigh3(C)[0]
    ev_agree = float(((ev_t - ev_f).abs().amax(-1) / ev_t.abs().amax(-1)).max())
    print("eigh3 vs cusolver eigvalsh: max rel eigenvalue diff", ev_agree)

    with open(os.path.join(OUT, "correctness_job12.json"), "w") as f:
        json.dump({"eigval_max_rel_diff_random_spd": ev_agree, "rows": results}, f, indent=2)
    import csv
    keys = ["dataset", "method", "M", "N", "max_abs_diff", "median_abs_diff", "p99_abs_diff", "max_rel_diff", "median_rel_diff",
            "n_diff_gt_1e-4", "n_diff_gt_1e-3", "n_nan_fast", "n_nan_old", "frac_bitwise_equal", "metrics_max_abs_change"]
    with open(os.path.join(OUT, "correctness_job12.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        for r in results: wr.writerow({k: r.get(k, "") for k in keys})
    print("DONE job12 correctness")

if __name__ == "__main__":
    main()
