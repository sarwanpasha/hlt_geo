import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json, csv
import numpy as np
from scipy.stats import wilcoxon

DIR = os.path.join(_ROOT, "results", "job13")
with open(f"{DIR}/summary_job13b_full.json") as f:
    S = json.load(f)

sample_ds = next(iter(S["downstream"]["mast3r"].values()))["coord_median"]
print("Downstream keys:", list(sample_ds.keys()))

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

ate_key = [k for k in sample_ds.keys() if "ate" in k.lower()][0]
ate_scale = 1.0 if "cm" in ate_key.lower() else 100.0
f5_key = [k for k in sample_ds.keys() if "5" in k and "f" in k.lower()][0]
f10_key = [k for k in sample_ds.keys() if "10" in k and "f" in k.lower()][0]
p90_key = "p90" if "p90" in sample_ds else [k for k in sample_ds.keys() if "90" in k][0]
p95_key = "p95" if "p95" in sample_ds else [k for k in sample_ds.keys() if "95" in k][0]
g10_key = "gor_10cm" if "gor_10cm" in sample_ds else [k for k in sample_ds.keys() if "gor" in k][0]
f_scale = 1.0 if sample_ds[f5_key] > 1.0 else 100.0
print(f"Using keys: ate={ate_key}(x{ate_scale}), f5={f5_key}(x{f_scale}), f10={f10_key}, p90={p90_key}, p95={p95_key}, g10={g10_key}")

print("\n=== 2. DOWNSTREAM RECONSTRUCTION (12 hard scenes per backbone) ===")
for bb in ["mast3r", "dust3r", "vggt_wp", "vggt_dep"]:
    ds = S["downstream"][bb]
    names = sorted(ds.keys())
    print(f"\n[DOWNSTREAM {bb.upper()}] (n={len(names)})")
    print(f"  {'Method':22s} | {'Chamf':>6s} {'F@5%':>6s} {'F@10%':>6s} {'ATE':>6s} {'P90':>6s} {'P95':>6s} {'GOR10':>6s} | Wins vs cmed (Ch/F5/F10/P90)")
    for m in KEY_M:
        get = lambda k, sc=100.0: np.array([ds[s][m][k] for s in names]) * sc
        cm  = lambda k, sc=100.0: np.array([ds[s]["coord_median"][k] for s in names]) * sc
        w_ch = int((get("chamfer") < cm("chamfer")).sum())
        w_f5 = int((get(f5_key, f_scale) > cm(f5_key, f_scale)).sum())
        w_f10 = int((get(f10_key, f_scale) > cm(f10_key, f_scale)).sum())
        w_p90 = int((get(p90_key) < cm(p90_key)).sum())
        print(f"  {m:22s} | {get('chamfer').mean():6.2f} {get(f5_key,f_scale).mean():6.2f} {get(f10_key,f_scale).mean():6.2f} {get(ate_key,ate_scale).mean():6.2f} {get(p90_key).mean():6.2f} {get(p95_key).mean():6.2f} {get(g10_key).mean():6.2f} | {w_ch:2d}/12  {w_f5:2d}/12  {w_f10:2d}/12  {w_p90:2d}/12")
    for m in ["aniso_mcd_tukey_wgm", "fast_skip_aniso_mean", "geom_aniso_mean"]:
        parts = []
        for k, sc, u in [("chamfer",100,"cm"),(f5_key,f_scale,"pp"),(p90_key,100,"cm"),(ate_key,ate_scale,"cm")]:
            a = np.array([ds[s][m][k] for s in names])*sc
            b = np.array([ds[s]["coord_median"][k] for s in names])*sc
            lo, hi = bci(a-b)
            parts.append(f"{k}:{(a-b).mean():+.2f}{u}[{lo:+.2f},{hi:+.2f}] p={wp(a,b):.4f}")
        print(f"  STATS {m:20s}: " + " | ".join(parts))

print("\n=== 3. GT STATIC vs GT DYNAMIC (TUM walking, 3 scenes) ===")
for bb in ["mast3r", "dust3r", "vggt_wp", "vggt_dep"]:
    sc = S["pointmap"][bb]
    dyn_scs = [s for s in sorted(sc.keys()) if "gt_dynamic" in sc[s]]
    print(f"\n[{bb.upper()}] dyn_scenes={dyn_scs}")
    for st in ["gt_static", "gt_dynamic"]:
        print(f"  Stratum: {st}")
        for m in ["coord_median", "conf_mean", "huber", "ransac", "aniso_mcd_tukey_wgm", "fast_skip_aniso_mean", "geom_aniso_mean"]:
            mn = np.mean([sc[s][st][m]["mean"] for s in dyn_scs])*100
            p90 = np.mean([sc[s][st][m]["p90"] for s in dyn_scs])*100
            p95 = np.mean([sc[s][st][m]["p95"] for s in dyn_scs])*100
            g10 = np.mean([sc[s][st][m]["gor_10cm"] for s in dyn_scs])*100
            print(f"    {m:22s}: mean={mn:6.2f}  p90={p90:6.2f}  p95={p95:6.2f}  gor10={g10:5.2f}%")

print("\n=== 4. ADVERSARIAL 40% SANITY CHECK (12 scenes per backbone) ===")
for bb in ["mast3r", "dust3r", "vggt_wp", "vggt_dep"]:
    adv = S["adv40_sanity"][bb]
    names = sorted(adv.keys())
    print(f"\n[ADV40 {bb.upper()}] (n={len(names)})")
    for m in ["coord_median", "aniso_mcd_tukey_wgm", "fast_skip_aniso_mean", "geom_aniso_mean"]:
        mn = np.mean([adv[s][m]["mean"] for s in names])*100
        med = np.mean([adv[s][m]["median"] for s in names])*100
        p90 = np.mean([adv[s][m]["p90"] for s in names])*100
        print(f"  {m:22s}: mean={mn:7.2f} cm | med={med:6.2f} cm | p90={p90:7.2f} cm")
