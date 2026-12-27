import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json
import numpy as np
import pandas as pd
from scipy import stats

LOCAL = os.path.join(_ROOT, "results", "job15")
df = pd.read_csv(f"{LOCAL}/results_job15b_straw3d.csv")
with open(f"{LOCAL}/summary_job15b_straw3d.json") as f:
    summ = json.load(f)

OURS = ["aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean", "aniso_mcd_ft_wgm", "aniso_mcd_ft_mean"]
BASELINES = [m for m in df["method"].unique() if m not in OURS]
KEY_METHODS = ["conf_mean", "coord_median", "wgm", "huber", "ransac", "gwgm_orig", "core_ft_mean", "aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean"]

def boot_ci(diff, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

# First check GT biology (weight & GT 3D cobot traits) from first backbone's scan list
scans0 = summ["backbones"]["mast3r"]["scans"]
gt_by_b = {}
for s in scans0:
    gt_by_b.setdefault(s["berry"], {})[s["day"]] = s
gt_d1_v, gt_d3_v, gt_d1_av, gt_d3_av, gt_d1_rg, gt_d3_rg, gt_d1_w, gt_d3_w = [], [], [], [], [], [], [], []
for b, dm in gt_by_b.items():
    if 1 in dm and 3 in dm:
        r1, r3 = dm[1], dm[3]
        gt_d1_v.append(r1["gt_traits"]["hull_vol"]); gt_d3_v.append(r3["gt_traits"]["hull_vol"])
        gt_d1_av.append(r1["gt_traits"]["av_ratio"]); gt_d3_av.append(r3["gt_traits"]["av_ratio"])
        gt_d1_rg.append(r1["gt_traits"]["roughness_med"]); gt_d3_rg.append(r3["gt_traits"]["roughness_med"])
        gt_d1_w.append(r1["weight_g"]); gt_d3_w.append(r3["weight_g"])

def ptest(a, b):
    a, b = np.array(a), np.array(b)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = b[ok] - a[ok]
    return float(np.mean(diff / (np.abs(a[ok]) + 1e-12)) * 100), float(np.mean(diff) / np.std(diff, ddof=1)), float(stats.wilcoxon(a[ok], b[ok]).pvalue)

print("=== GROUND-TRUTH COBOT 3D & GRAVIMETRIC SENESCENCE (n=41 berries, Day 1 -> Day 3) ===")
for name, a, b in [("Weight (g)", gt_d1_w, gt_d3_w), ("GT Hull Vol", gt_d1_v, gt_d3_v), ("GT A/V Ratio", gt_d1_av, gt_d3_av), ("GT Roughness", gt_d1_rg, gt_d3_rg)]:
    pct, d, p = ptest(a, b)
    print(f"  {name:15s}: {pct:+6.2f}%  Cohen d={d:+.3f}  Wilcoxon p={p:.2e}")
gt_all_v = np.array([s["gt_traits"]["hull_vol"] for s in scans0])
gt_all_w = np.array([s["weight_g"] for s in scans0])
ok = np.isfinite(gt_all_v) & np.isfinite(gt_all_w)
print(f"  GT Vol vs Weight (n={ok.sum()}): r={stats.pearsonr(gt_all_v[ok], gt_all_w[ok]).statistic:.3f}, rho={stats.spearmanr(gt_all_v[ok], gt_all_w[ok]).statistic:.3f}")
dv_gt = (np.array(gt_d1_v) - np.array(gt_d3_v)) / np.array(gt_d1_v) * 100
dw_gt = (np.array(gt_d1_w) - np.array(gt_d3_w)) / np.array(gt_d1_w) * 100
ok2 = np.isfinite(dv_gt) & np.isfinite(dw_gt)
print(f"  GT %VolLoss vs %WtLoss (n={ok2.sum()}): r={stats.pearsonr(dv_gt[ok2], dw_gt[ok2]).statistic:.3f}, rho={stats.spearmanr(dv_gt[ok2], dw_gt[ok2]).statistic:.3f}")

for bb in ["mast3r", "dust3r", "vggt"]:
    print(f"\n==================== {bb.upper()} (STRAW3D-FRESHNESS, 123 scans) ====================")
    bb_d = summ["backbones"][bb]
    p3d = bb_d["pooled_3d"]
    bf = bb_d["bio_findings"]
    print("--- Pooled 3D Accuracy (normalized to GT bounding-box diag) ---")
    print(f"{'method':22s} | {'mean':>7s} {'med':>7s} {'p90':>7s} {'p95':>7s} {'>5%%':>6s}")
    for m in KEY_METHODS:
        if m in p3d:
            r = p3d[m]
            print(f"{m:22s} | {r['mean']:7.4f} {r['median']:7.4f} {r['p90']:7.4f} {r['p95']:7.4f} {r['gross_5pct']*100:6.2f}")

    # Scan-level paired tests
    sub = df[(df["backbone"] == bb) & (df["berry"] != -1)]
    piv = sub.pivot_table(index=["berry", "day"], columns="method", values=["mean", "median", "p90", "p95", "gross_5pct"])
    print("\n--- Scan-level paired tests (n=123): aniso_mcd_tukey_wgm & mean vs coord_median & best baseline ---")
    for met in ["mean", "median", "p90", "p95", "gross_5pct"]:
        base_means = {b: piv[met][b].dropna().mean() for b in BASELINES if b in piv[met].columns}
        best_base = min(base_means, key=base_means.get)
        for ours_m in ["aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean"]:
            a = piv[met][ours_m].values
            c = piv[met]["coord_median"].values
            b = piv[met][best_base].values
            ok_c = np.isfinite(a) & np.isfinite(c)
            ok_b = np.isfinite(a) & np.isfinite(b)
            dc, db = a[ok_c] - c[ok_c], a[ok_b] - b[ok_b]
            ci_c = boot_ci(dc)
            pc = float(stats.wilcoxon(a[ok_c], c[ok_c]).pvalue) if np.any(dc != 0) else 1.0
            pb = float(stats.wilcoxon(a[ok_b], b[ok_b]).pvalue) if np.any(db != 0) else 1.0
            print(f"  {met:10s} | {ours_m[10:]:10s} vs med: Δ={dc.mean():+.5f} [{ci_c[0]:+.5f},{ci_c[1]:+.5f}] wins={(dc<0).sum()}/{ok_c.sum()} p={pc:.2e} | vs best({best_base:12s}): Δ={db.mean():+.5f} wins={(db<0).sum()}/{ok_b.sum()} p={pb:.2e}")

    print("\n--- Biological Trait Recovery & Senescence Dynamics ---")
    print(f"{'method':22s} | {'vol_r':>5s} {'vMAE%':>6s} {'av_r':>5s} {'rg_r':>5s} {'v_wt_r':>6s} {'dV_dW':>6s} | {'d1->3V%':>7s} {'d_V':>6s} {'p_V':>8s} | {'d1->3Rg%':>8s} {'p_Rg':>8s} | {'FvR_AV':>6s} {'FvR_Rg':>6s}")
    for m in KEY_METHODS:
        if m in bf:
            x = bf[m]
            print(f"{m:22s} | {x['vol_vs_gt']['r']:5.3f} {x['vol_vs_gt']['rel_mae']*100:6.1f} {x['av_vs_gt']['r']:5.3f} {x['rough_vs_gt']['r']:5.3f} "
                  f"{x['vol_vs_weight']['r']:6.3f} {x['vol_loss_vs_weight_loss']['r']:6.3f} | "
                  f"{x['longit_vol_d1_d3']['pct_change']:+7.1f} {x['longit_vol_d1_d3']['cohen_d']:+6.3f} {x['longit_vol_d1_d3']['wilcoxon_p']:8.2e} | "
                  f"{x['longit_rough_d1_d3']['pct_change']:+8.1f} {x['longit_rough_d1_d3']['wilcoxon_p']:8.2e} | "
                  f"{x['fresh_vs_rotten_av']['auroc']:6.3f} {x['fresh_vs_rotten_rough']['auroc']:6.3f}")
