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

OURS = ["aniso_mcd_tukey_wgm", "aniso_mcd_ft_wgm", "fast_skip_aniso_mean", "fast_skip_aniso_wgm", "geom_aniso_mean"]
BASE_ALL = ["coord_median", "conf_mean", "wgm", "unweighted_gm", "huber", "ransac", "gwgm_orig", "cgm_orig", "tc_gwgm", "core_ft_mean"]

# 1. Compact Pointmap table per backbone (overall + key baselines + all ours)
print("=== 1. POINTMAP OVERALL (28 scenes, stratum='all') ===")
for bb in ["mast3r", "dust3r", "vggt_wp", "vggt_dep"]:
    sc = S["pointmap"][bb]
    names = sorted(sc.keys())
    print(f"\n[{bb.upper()}] (n={len(names)})")
    print(f"  {'Method':22s} | {'Mean':>6s} {'Med':>6s} {'P90':>6s} {'P95':>6s} {'GOR10':>6s} {'GOR25':>6s} | Wins vs cmed (Mn/P90/P95/G10)")
    for m in ["coord_median", "conf_mean", "wgm", "unweighted_gm", "huber", "ransac", "core_ft_mean"] + OURS:
        arr = lambda k: np.array([sc[s]["all"][m][k] for s in names]) * 100.0
        cm = lambda k: np.array([sc[s]["all"]["coord_median"][k] for s in names]) * 100.0
        w_mn = int((arr("mean") < cm("mean")).sum())
        w_90 = int((arr("p90") < cm("p90")).sum())
        w_95 = int((arr("p95") < cm("p95")).sum())
        w_g1 = int((arr("gor_10cm") < cm("gor_10cm")).sum())
        print(f"  {m:22s} | {arr('mean').mean():6.2f} {arr('median').mean():6.2f} {arr('p90').mean():6.2f} {arr('p95').mean():6.2f} {arr('gor_10cm').mean():6.2f} {arr('gor_25cm').mean():6.2f} | {w_mn:2d}/28  {w_90:2d}/28  {w_95:2d}/28  {w_g1:2d}/28")
    # Stats for fast_skip_aniso_mean, geom_aniso_mean, aniso_mcd_tukey_wgm vs cmed
    for m in ["aniso_mcd_tukey_wgm", "fast_skip_aniso_mean", "geom_aniso_mean"]:
        parts = []
        for k, u in [("mean","cm"),("p90","cm"),("p95","cm"),("gor_10cm","pp")]:
            a = np.array([sc[s]["all"][m][k] for s in names])*100.0
            b = np.array([sc[s]["all"]["coord_median"][k] for s in names])*100.0
            lo, hi = bci(a-b)
            parts.append(f"{k}:{(a-b).mean():+.2f}{u}[{lo:+.2f},{hi:+.2f}] p={wp(a,b):.4f}")
        print(f"  STATS {m:20s}: " + " | ".join(parts))

# Check keys of tum_walking_xyz
print("\n=== TUM WALKING KEYS ===", list(S["pointmap"]["mast3r"]["tum_walking_xyz"].keys()))
