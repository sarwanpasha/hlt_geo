#!/usr/bin/env python3
import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""job11b: re-time the 6 anisotropic methods at full 512x384 using M-chunked calls
(cusolver batched eigh rejects ~196k batches in one call). Same protocol as job11.
Chunking adds only sequential launches; the chunked time is the reported full-image time."""
import os, sys, csv, json, numpy as np, torch
from experiments import run_job11_runtime_bench as J
CH=int(os.environ.get("CHUNK","32768"))
ANISO=[m for m in J.METHODS if m.startswith("aniso")]
def chunked(fn):
    def g(X,w):
        return torch.cat([fn(X[i:i+CH],w[i:i+CH]) for i in range(0,X.shape[0],CH)],0)
    return g
old=list(csv.DictReader(open(os.path.join(J.OUT,"results_job11_runtime.csv"))))
for r in old:
    for k in ["N","M"]: r[k]=int(r[k])
    for k in ["mean_s","std_s","median_s","ms_total","us_per_pixel","ms_per_full_512x384","mpix_per_s","peak_mem_MB"]:
        r[k]=float(r[k]) if r.get(k) not in (None,"") else None
keep=[r for r in old if not (r["device"]=="gpu" and r["M"]==J.FULL and r["method"] in ANISO)]
new=[]
for N in J.NS:
    Xn,wn=J.make_data(J.FULL,N,seed=N)
    X=torch.as_tensor(Xn,device="cuda"); w=torch.as_tensor(wn,device="cuda").clamp_min(1e-8)
    for m in ANISO:
        torch.cuda.reset_peak_memory_stats()
        ts=J.time_gpu(chunked(J.METHODS[m]),X,w); mean=float(ts.mean())
        r={"device":"gpu","method":m,"N":N,"M":J.FULL,"mean_s":mean,"std_s":float(ts.std(ddof=1)),
           "median_s":float(np.median(ts)),"ms_total":mean*1e3,"us_per_pixel":mean/J.FULL*1e6,
           "ms_per_full_512x384":mean*1e3,"mpix_per_s":J.FULL/mean/1e6,
           "peak_mem_MB":torch.cuda.max_memory_allocated()/2**20,"repeats":J.REPS,"error":"",
           "note":f"chunked M={CH}"}
        new.append(r); print(f"[GPU chunked] N={N} {m:22s} {r['ms_total']:.2f} ms",flush=True)
rows=keep+new
cols=["device","method","N","M","mean_s","std_s","median_s","ms_total","us_per_pixel","ms_per_full_512x384","mpix_per_s","peak_mem_MB","repeats","error","note"]
with open(os.path.join(J.OUT,"results_job11_runtime.csv"),"w",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=cols); wr.writeheader()
    for r in rows: wr.writerow({c:r.get(c,"") for c in cols})
s=json.load(open(os.path.join(J.OUT,"summary_job11_runtime.json"))); s["rows"]=rows
s["protocol"]["aniso_full_image"]=f"anisotropic methods at full image timed with M-chunks of {CH} (cusolver batch limit)"
json.dump(s,open(os.path.join(J.OUT,"summary_job11_runtime.json"),"w"),indent=2)
J.make_figure(rows,torch.cuda.get_device_name(0)); print("DONE job11b")
