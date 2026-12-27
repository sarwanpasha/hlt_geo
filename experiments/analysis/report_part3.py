import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json
import numpy as np
from scipy.stats import wilcoxon

DIR = os.path.join(_ROOT, "results", "job13")
with open(f"{DIR}/summary_job13b_full.json") as f:
    S = json.load(f)

def bci(d, n=5000):
    rng = np.random.default_rng(42)
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0: return (np.nan, np.nan)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def wp(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < 3 or np.all(d == 0): return np.nan
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)

KEY_M = ["coord_median", "conf_mean", "wgm", "unweighted_gm", "huber", "ransac", "core_ft_mean",
         "aniso_mcd_tukey_wgm", "fast_skip_aniso_mean", "fast_skip_aniso_wgm", "geom_aniso_mean"]

print("=== VGGT DOWNSTREAM (12 scenes) ===")
for bb in ["vggt_wp", "vggt_dep"]:
    ds = S["downstream"][bb]
    names = sorted(ds.keys())
    print(f"\n[DOWNSTREAM {bb.upper()}] (n={len(names)})")
    print(f"  {'Method':22s} | {'Chamf':>6s} {'F@5%':>6s} {'F@10%':>6s} {'ATE':>6s} {'P90':>6s} {'P95':>6s} {'GOR10':>6s} | Wins vs cmed (Ch/F5/F10/P90)")
    for m in KEY_M:
        get = lambda k, sc=100.0: np.array([ds[s][m][k] for s in names]) * sc
        cm  = lambda k, sc=100.0: np.array([ds[s]["coord_median"][k] for s in names]) * sc
        w_ch = int((get("chamfer") < cm("chamfer")).sum())
        w_f5 = int((get("fscore_5cm") > cm("fscore_5cm")).sum())
        w_f10 = int((get("fscore_10cm") > cm("fscore_10cm")).sum())
        w_p90 = int((get("p90") < cm("p90")).sum())
        print(f"  {m:22s} | {get('chamfer').mean():6.2f} {get('fscore_5cm').mean():6.2f} {get('fscore_10cm').mean():6.2f} {get('ate_rmse').mean():6.2f} {get('p90').mean():6.2f} {get('p95').mean():6.2f} {get('gor_10cm').mean():6.2f} | {w_ch:2d}/12  {w_f5:2d}/12  {w_f10:2d}/12  {w_p90:2d}/12")
    for m in ["aniso_mcd_tukey_wgm", "fast_skip_aniso_mean", "geom_aniso_mean"]:
        parts = []
        for k, sc, u in [("chamfer",100,"cm"),("fscore_5cm",100,"pp"),("p90",100,"cm"),("ate_rmse",100,"cm")]:
            a = np.array([ds[s][m][k] for s in names])*sc
            b = np.array([ds[s]["coord_median"][k] for s in names])*sc
            lo, hi = bci(a-b)
            parts.append(f"{k}:{(a-b).mean():+.2f}{u}[{lo:+.2f},{hi:+.2f}] p={wp(a,b):.4f}")
        print(f"  STATS {m:20s}: " + " | ".join(parts))

print("\n=== PER-REGIME POINTMAP SUMMARY (ALL 4 BACKBONES) ===")
def get_regime(tag):
    if tag.startswith("7scenes_"): return "wb_" + tag.split("_")[-1]
    if "walking" in tag: return "tum_dyn"
    if "notex" in tag: return "tum_notex"
    return "tum_std"

BASE_NO_CMED = ["conf_mean", "wgm", "unweighted_gm", "huber", "ransac", "gwgm_orig", "cgm_orig", "tc_gwgm", "core_ft_mean"]
for bb in ["mast3r", "dust3r", "vggt_wp", "vggt_dep"]:
    sc = S["pointmap"][bb]
    names = sorted(sc.keys())
    print(f"\n[{bb.upper()}]")
    for reg in ["wb_s20", "wb_s40", "wb_s60", "tum_dyn", "tum_notex", "tum_std"]:
        rs = [s for s in names if get_regime(s) == reg]
        if not rs: continue
        avg = lambda m, k: np.mean([sc[s]["all"][m][k] for s in rs])*100
        win = lambda m, k: sum(sc[s]["all"][m][k] < sc[s]["all"]["coord_median"][k] for s in rs)
        bb_p90 = min(BASE_NO_CMED, key=lambda m: avg(m, "p90"))
        print(f"  {reg:9s}(n={len(rs):2d}) | P90: cmed={avg('coord_median','p90'):5.1f} bestB({bb_p90[:5]})={avg(bb_p90,'p90'):5.1f} orig={avg('aniso_mcd_tukey_wgm','p90'):5.1f}({win('aniso_mcd_tukey_wgm','p90')}/{len(rs)}) skipM={avg('fast_skip_aniso_mean','p90'):5.1f}({win('fast_skip_aniso_mean','p90')}/{len(rs)}) geom={avg('geom_aniso_mean','p90'):5.1f}({win('geom_aniso_mean','p90')}/{len(rs)}) | Mean: cmed={avg('coord_median','mean'):5.1f} skipM={avg('fast_skip_aniso_mean','mean'):5.1f} geom={avg('geom_aniso_mean','mean'):5.1f} | GOR10: cmed={avg('coord_median','gor_10cm'):4.1f} orig={avg('aniso_mcd_tukey_wgm','gor_10cm'):4.1f} skipM={avg('fast_skip_aniso_mean','gor_10cm'):4.1f} geom={avg('geom_aniso_mean','gor_10cm'):4.1f}")
