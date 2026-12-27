#!/usr/bin/env python3
import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""job12_runtime_bench -- runtime benchmark of the fast (closed-form 3x3 eigh) anisotropic aggregators.

Same protocol as job11 (run_job11_runtime_bench.py): synthetic make_data, GPU-resident inputs,
torch.cuda.synchronize before/after, 3 warmups + 10 repeats, N in {5,10,20}, M in {10000, 196608},
CPU single-thread M=1000 N=10. All 17 methods timed in the same job.
  * variant "fast": the 6 anisotropic methods use fast_aniso (closed-form eigh3), ONE batched call
    even at full 512x384 (no chunking). The other 11 methods are the unchanged job11 implementations.
  * variant "orig_chunked": the original (cusolver eigh) anisotropic methods at full image, timed with
    M-chunks of 10000 exactly as job11b, for a same-node speedup reference.
  * variant "orig": original anisotropic methods at M=10000 (one call).
"""
import os, sys, json, csv, platform
os.environ.setdefault("JOB11_OUT", os.path.join(RESULTS_ROOT, "job12"))
import numpy as np
import torch

from experiments import run_job11_runtime_bench as J
from hltgeo import fast_aniso as FA
from hltgeo import round2_common as RC

OUT = os.environ["JOB11_OUT"]; os.makedirs(OUT, exist_ok=True)
FULL = J.FULL
CH = 10000
ANISO = [m for m in J.METHODS if m.startswith("aniso")]

FAST = {}
for m in ["aniso_ft_wgm", "aniso_ft_mean"]:
    fu = "wgm" if m.endswith("wgm") else "mean"
    FAST[m] = (lambda fu: lambda X, w: FA.batched_aniso_flat_top_fast(X, w, tau1=2.0, tau2=3.5, cap=3.0, fusion=fu))(fu)
for m, kw in RC.NEW_METHODS.items():
    FAST[m] = (lambda kw: lambda X, w: FA.strict_core_aniso_diag_fast(X, w, **kw)["est"])(kw)

def chunked(fn, ch=CH):
    def g(X, w):
        return torch.cat([fn(X[i:i + ch], w[i:i + ch]) for i in range(0, X.shape[0], ch)], 0)
    return g

def row(device, variant, method, N, M, ts, peak=None, note=""):
    mean = float(ts.mean())
    return {"device": device, "variant": variant, "method": method, "N": N, "M": M,
            "mean_s": mean, "std_s": float(ts.std(ddof=1)), "median_s": float(np.median(ts)),
            "ms_total": mean * 1e3, "us_per_pixel": mean / M * 1e6,
            "ms_per_full_512x384": mean / M * FULL * 1e3, "mpix_per_s": M / mean / 1e6,
            "peak_mem_MB": peak, "repeats": J.REPS, "error": "", "note": note}

def main():
    assert torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0)
    rows = []
    print(f"GPU: {gpu_name}; torch {torch.__version__}; host {os.environ.get("HLTGEO_HOST_LABEL", "gpu-node")}", flush=True)
    for N in J.NS:
        for M in J.MS:
            Xn, wn = J.make_data(M, N, seed=N)
            X = torch.as_tensor(Xn, device="cuda"); w = torch.as_tensor(wn, device="cuda").clamp_min(1e-8)
            for name in J.METHODS:
                fn = FAST[name] if name in FAST else J.METHODS[name]
                variant = "fast" if name in FAST else "unchanged"
                torch.cuda.reset_peak_memory_stats()
                try:
                    ts = J.time_gpu(fn, X, w); err = ""
                except RuntimeError as e:
                    ts = None; err = str(e)[:200]; torch.cuda.empty_cache()
                if ts is not None:
                    r = row("gpu", variant, name, N, M, ts, torch.cuda.max_memory_allocated() / 2**20,
                            "one call, closed-form eigh3" if name in FAST else "")
                else:
                    r = {"device": "gpu", "variant": variant, "method": name, "N": N, "M": M, "error": err}
                rows.append(r)
                print(f"[GPU {variant}] N={N:2d} M={M:6d} {name:22s} " + (
                    f"{r['ms_total']:9.3f} ms | std {r['std_s']*1e3:.3f} ms" if ts is not None else f"ERROR {err}"), flush=True)
            # original anisotropic implementations, same node
            for name in ANISO:
                if M == FULL:
                    fn = chunked(J.METHODS[name]); variant = "orig_chunked"; note = f"original cusolver eigh, chunked M={CH} (as job11b)"
                else:
                    fn = J.METHODS[name]; variant = "orig"; note = "original cusolver eigh, one call"
                torch.cuda.reset_peak_memory_stats()
                ts = J.time_gpu(fn, X, w)
                r = row("gpu", variant, name, N, M, ts, torch.cuda.max_memory_allocated() / 2**20, note)
                rows.append(r)
                print(f"[GPU {variant}] N={N:2d} M={M:6d} {name:22s} {r['ms_total']:9.3f} ms | std {r['std_s']*1e3:.3f} ms", flush=True)
            del X, w; torch.cuda.empty_cache()

    torch.set_num_threads(1)
    Mc, Nc = 1000, 10
    Xn, wn = J.make_data(Mc, Nc, seed=Nc)
    Xc = torch.as_tensor(Xn); wc = torch.as_tensor(wn).clamp_min(1e-8)
    for name in J.METHODS:
        for variant, fn in ([("unchanged", J.METHODS[name])] if name not in FAST else [("fast", FAST[name]), ("orig", J.METHODS[name])]):
            ts = J.time_cpu(fn, Xc, wc)
            r = row("cpu_1thread", variant, name, Nc, Mc, ts)
            rows.append(r)
            print(f"[CPU1 {variant}] {name:22s} {r['us_per_pixel']:10.3f} us/px", flush=True)

    cols = ["device", "variant", "method", "N", "M", "mean_s", "std_s", "median_s", "ms_total", "us_per_pixel",
            "ms_per_full_512x384", "mpix_per_s", "peak_mem_MB", "repeats", "error", "note"]
    with open(os.path.join(OUT, "results_job12_runtime.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader()
        for r in rows: wr.writerow({c: r.get(c, "") for c in cols})

    # speedup summary at full image
    def get(variant, method, N, M=FULL, device="gpu"):
        for r in rows:
            if r["device"] == device and r["variant"] == variant and r["method"] == method and r["N"] == N and r["M"] == M and r.get("ms_total") is not None:
                return r["ms_total"]
        return None
    speed = {}
    for N in J.NS:
        for m in ANISO:
            f_, o_ = get("fast", m, N), get("orig_chunked", m, N)
            speed[f"{m}_N{N}"] = {"fast_full_ms": f_, "orig_chunked_full_ms": o_, "speedup": (o_ / f_) if (f_ and o_) else None}
    summary = {"gpu": gpu_name, "torch": torch.__version__, "host": os.environ.get("HLTGEO_HOST_LABEL", "gpu-node"),
               "protocol": {"warmups_gpu": J.WARM, "repeats": J.REPS, "sync": "torch.cuda.synchronize before/after",
                            "inputs": "resident on device (no H2D/D2H)", "full_image": f"{J.H}x{J.W}={FULL}",
                            "cpu": "same batched torch code, torch.set_num_threads(1), M=1000, N=10",
                            "aniso_fast": "closed-form 3x3 symmetric eigh (fast_eigh.eigh3), single batched call at full image, no chunking",
                            "aniso_orig_reference": f"original torch.linalg.eigh, chunked M={CH} at full image (job11b protocol)"},
               "speedup_full_image": speed, "rows": rows}
    with open(os.path.join(OUT, "summary_job12_runtime.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(speed, indent=1))
    print("DONE job12 runtime", flush=True)

if __name__ == "__main__":
    main()
