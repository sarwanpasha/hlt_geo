import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json, csv, math
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

DIR = os.path.join(_ROOT, "results", "job13")
with open(f"{DIR}/summary_job13b_full.json") as f:
    S = json.load(f)

print("Top-level keys:", list(S.keys()))
for k in ("pointmap", "downstream", "adv40_sanity"):
    if k in S:
        print(f"  {k} backbones:", {bb: len(v) for bb, v in S[k].items()})

# Classify regimes
def get_regime(tag):
    if tag.startswith("7scenes_"):
        stride = tag.split("_")[-1]
        return f"wide_baseline_{stride}"
    if "walking" in tag:
        return "tum_dynamic"
    if "notex" in tag:
        return "tum_low_texture"
    return "tum_standard"

def get_coarse_regime(tag):
    if tag.startswith("7scenes_"):
        return "wide_baseline"
    if "walking" in tag:
        return "tum_dynamic"
    if "notex" in tag:
        return "tum_low_texture"
    return "tum_standard"

METHODS_FOCUS = [
    "coord_median", "conf_mean", "wgm", "unweighted_gm", "huber", "ransac",
    "gwgm_orig", "cgm_orig", "tc_gwgm", "core_ft_mean",
    "aniso_mcd_tukey_wgm", "aniso_mcd_ft_wgm",
    "fast_skip_aniso_mean", "fast_skip_aniso_wgm", "geom_aniso_mean",
]
OURS = ["aniso_mcd_tukey_wgm", "aniso_mcd_ft_wgm", "fast_skip_aniso_mean", "fast_skip_aniso_wgm", "geom_aniso_mean"]
BASELINES_NO_CMED = [m for m in METHODS_FOCUS if m not in OURS and m != "coord_median"]

def bootstrap_ci(diffs, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))

def wilcoxon_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    d = d[np.isfinite(d)]
    if len(d) < 3 or np.all(d == 0):
        return np.nan
    try:
        return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return np.nan

# 1. POINTMAP SUMMARY: per backbone x regime (overall + strata)
print("\n================ POINTMAP RESULTS (stratum='all', cm / %) ================")
for bb in ["mast3r", "dust3r", "vggt_wp", "vggt_dep"]:
    if bb not in S["pointmap"]:
        continue
    scenes = S["pointmap"][bb]
    print(f"\n--- BACKBONE: {bb} ({len(scenes)} scenes) ---")
    # Check available strata
    sample_scene = next(iter(scenes.values()))
    print("  Sample keys:", list(sample_scene.keys()))
    if "strata" in sample_scene:
        print("  Sample strata:", list(sample_scene["strata"].keys()))
    elif "all" in sample_scene:
        print("  Direct strata keys:", list(sample_scene.keys()))
    
    # Determine structure
    def get_stratum(sc_obj, st):
        if "strata" in sc_obj:
            return sc_obj["strata"].get(st)
        return sc_obj.get(st)

    # Print overall across all 28 scenes
    metrics = ["mean", "median", "p90", "p95", "gor_10cm", "gor_25cm"]
    print(f"  {'Method':22s} | {'Mean(cm)':>8s} {'Med(cm)':>8s} {'P90(cm)':>8s} {'P95(cm)':>8s} {'GOR10%':>7s} {'GOR25%':>7s} | Wins vs cmed (mean/p90/p95/gor10)")
    cmed_vals = {met: [] for met in metrics}
    sc_names = sorted(scenes.keys())
    for sc in sc_names:
        st = get_stratum(scenes[sc], "all")
        for met in metrics:
            cmed_vals[met].append(st["coord_median"][met])
    for m in METHODS_FOCUS:
        vals = {met: [] for met in metrics}
        for sc in sc_names:
            st = get_stratum(scenes[sc], "all")
            for met in metrics:
                vals[met].append(st[m][met])
        wins = {}
        for met in ("mean", "p90", "p95", "gor_10cm"):
            a = np.array(vals[met]); b = np.array(cmed_vals[met])
            wins[met] = f"{int(np.sum(a < b))}/{len(a)}"
        print(f"  {m:22s} | {np.mean(vals['mean'])*100:8.2f} {np.mean(vals['median'])*100:8.2f} {np.mean(vals['p90'])*100:8.2f} {np.mean(vals['p95'])*100:8.2f} {np.mean(vals['gor_10cm'])*100:7.2f} {np.mean(vals['gor_25cm'])*100:7.2f} | {wins['mean']} / {wins['p90']} / {wins['p95']} / {wins['gor_10cm']}")

    # Wilcoxon & bootstrap CI for OURS vs coord_median across all 28 scenes
    print("  [Stats OURS vs coord_median across all scenes: delta = ours - cmed (negative = ours better)]")
    for m in OURS:
        line = f"    {m:22s}:"
        for met in ("mean", "p90", "p95", "gor_10cm"):
            a = np.array([get_stratum(scenes[sc], "all")[m][met] for sc in sc_names])
            b = np.array(cmed_vals[met])
            scale = 100.0
            d = (a - b) * scale
            lo, hi = bootstrap_ci(d)
            p = wilcoxon_p(a, b)
            unit = "pp" if "gor" in met else "cm"
            line += f" {met}={d.mean():+.2f}{unit} [{lo:+.2f},{hi:+.2f}] p={p:.4f} |"
        print(line)

    # Per regime breakdown
    regimes = ["wide_baseline_s20", "wide_baseline_s40", "wide_baseline_s60", "tum_dynamic", "tum_low_texture", "tum_standard"]
    print("  [Per-regime Mean / P90 / P95 (cm) & GOR@10cm (%): cmed vs best_base vs aniso_mcd_tukey_wgm vs fast_skip_aniso_mean vs geom_aniso_mean]")
    for reg in regimes:
        r_scs = [sc for sc in sc_names if get_regime(sc) == reg]
        if not r_scs: continue
        def avg(m, met):
            return np.mean([get_stratum(scenes[sc], "all")[m][met] for sc in r_scs]) * 100.0
        def wins_cmed(m, met):
            return sum(get_stratum(scenes[sc], "all")[m][met] < get_stratum(scenes[sc], "all")["coord_median"][met] for sc in r_scs)
        best_base_p90 = min(BASELINES_NO_CMED, key=lambda m: avg(m, "p90"))
        print(f"    {reg:18s} (n={len(r_scs):2d}): "
              f"P90 cmed={avg('coord_median','p90'):5.1f} bestB({best_base_p90[:6]})={avg(best_base_p90,'p90'):5.1f} orig={avg('aniso_mcd_tukey_wgm','p90'):5.1f}({wins_cmed('aniso_mcd_tukey_wgm','p90')}/{len(r_scs)}) "
              f"skipM={avg('fast_skip_aniso_mean','p90'):5.1f}({wins_cmed('fast_skip_aniso_mean','p90')}/{len(r_scs)}) "
              f"geom={avg('geom_aniso_mean','p90'):5.1f}({wins_cmed('geom_aniso_mean','p90')}/{len(r_scs)}) | "
              f"Mean cmed={avg('coord_median','mean'):5.1f} orig={avg('aniso_mcd_tukey_wgm','mean'):5.1f} skipM={avg('fast_skip_aniso_mean','mean'):5.1f} geom={avg('geom_aniso_mean','mean'):5.1f}")

    # Dynamic static vs dynamic pixels
    dyn_scs = [sc for sc in sc_names if get_regime(sc) == "tum_dynamic"]
    if dyn_scs:
        print("  [TUM Dynamic GT Static vs Dynamic/Occluded pixels]")
        for st_name in ("static", "dynamic"):
            valid = [sc for sc in dyn_scs if get_stratum(scenes[sc], st_name) is not None]
            if not valid: continue
            def avg_st(m, met):
                return np.mean([get_stratum(scenes[sc], st_name)[m][met] for sc in valid]) * 100.0
            print(f"    stratum={st_name:8s} (n={len(valid)}): "
                  f"Mean cmed={avg_st('coord_median','mean'):5.1f} orig={avg_st('aniso_mcd_tukey_wgm','mean'):5.1f} skipM={avg_st('fast_skip_aniso_mean','mean'):5.1f} geom={avg_st('geom_aniso_mean','mean'):5.1f} | "
                  f"P90 cmed={avg_st('coord_median','p90'):5.1f} orig={avg_st('aniso_mcd_tukey_wgm','p90'):5.1f} skipM={avg_st('fast_skip_aniso_mean','p90'):5.1f} geom={avg_st('geom_aniso_mean','p90'):5.1f} | "
                  f"GOR10 cmed={avg_st('coord_median','gor_10cm'):5.1f}% orig={avg_st('aniso_mcd_tukey_wgm','gor_10cm'):5.1f}% skipM={avg_st('fast_skip_aniso_mean','gor_10cm'):5.1f}% geom={avg_st('geom_aniso_mean','gor_10cm'):5.1f}%")

    # Difficulty strata (e.g., high_disagreement / top20_spread if present)
    extra_strata = [k for k in (sample_scene["strata"].keys() if "strata" in sample_scene else sample_scene.keys()) if k not in ("all", "static", "dynamic", "meta")]
    if extra_strata:
        print("  [Extra difficulty strata across all scenes]")
        for st_name in extra_strata:
            valid = [sc for sc in sc_names if get_stratum(scenes[sc], st_name) is not None and isinstance(get_stratum(scenes[sc], st_name), dict) and "coord_median" in get_stratum(scenes[sc], st_name)]
            if not valid: continue
            def avg_st(m, met):
                return np.mean([get_stratum(scenes[sc], st_name)[m][met] for sc in valid]) * 100.0
            def wins_st(m, met):
                return sum(get_stratum(scenes[sc], st_name)[m][met] < get_stratum(scenes[sc], st_name)["coord_median"][met] for sc in valid)
            print(f"    stratum={st_name:18s} (n={len(valid):2d}): "
                  f"Mean cmed={avg_st('coord_median','mean'):5.1f} orig={avg_st('aniso_mcd_tukey_wgm','mean'):5.1f}({wins_st('aniso_mcd_tukey_wgm','mean')}/{len(valid)}) "
                  f"skipM={avg_st('fast_skip_aniso_mean','mean'):5.1f}({wins_st('fast_skip_aniso_mean','mean')}/{len(valid)}) "
                  f"geom={avg_st('geom_aniso_mean','mean'):5.1f}({wins_st('geom_aniso_mean','mean')}/{len(valid)}) | "
                  f"P90 cmed={avg_st('coord_median','p90'):5.1f} orig={avg_st('aniso_mcd_tukey_wgm','p90'):5.1f} skipM={avg_st('fast_skip_aniso_mean','p90'):5.1f} geom={avg_st('geom_aniso_mean','p90'):5.1f}")
