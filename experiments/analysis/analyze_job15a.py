import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json
import numpy as np
import pandas as pd
from scipy import stats

LOCAL = os.path.join(_ROOT, "results", "job15")
df = pd.read_csv(f"{LOCAL}/results_job15a_c3vdv2.csv")
with open(f"{LOCAL}/summary_job15a_c3vdv2.json") as f:
    summ = json.load(f)

OURS = ["aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean", "aniso_mcd_ft_wgm", "aniso_mcd_ft_mean"]
BASELINES = [m for m in df["method"].unique() if m not in OURS]

def boot_ci(diff, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

METRICS = ["mean", "median", "p90", "p95", "gross_5mm", "gross_10mm", "normal_med_deg", "fold_relief_err_mm", "lumen_rad_err_mm"]

for bb in ["mast3r", "dust3r", "vggt"]:
    print(f"\n==================== {bb.upper()} (C3VDv2) ====================")
    p_all = df[(df["backbone"] == bb) & (df["seq"] == "POOLED") & (df["regime"] == "all")].set_index("method")
    print("--- Pooled (all pixels across 72 frames) ---")
    print(f"{'method':22s} | {'mean':>7s} {'med':>7s} {'p90':>7s} {'p95':>7s} {'>5mm%':>7s} {'>10mm%':>7s} | {'norm°':>6s} {'fold':>6s} {'lumen':>6s}")
    for m in ["conf_mean", "coord_median", "wgm", "huber", "ransac", "gwgm_orig", "cgm_orig", "tc_gwgm", "core_ft_mean"] + OURS:
        if m in p_all.index:
            p = p_all.loc[m]
            print(f"{m:22s} | {p['mean']:7.3f} {p['median']:7.3f} {p['p90']:7.3f} {p['p95']:7.3f} {p['gross_5mm']*100:7.2f} {p['gross_10mm']*100:7.2f} | "
                  f"{p['normal_med_deg']:6.2f} {p['fold_relief_err_mm']:6.3f} {p['lumen_rad_err_mm']:6.3f}")

    sub = df[(df["backbone"] == bb) & (df["seq"] != "POOLED") & (df["regime"] == "all")]
    piv_frame = sub.pivot_table(index=["seq", "win", "ref_idx"], columns="method", values=METRICS)
    piv_seq = sub.groupby(["seq", "method"])[METRICS].mean().unstack("method")

    print("\n--- Frame-level & Seq-level paired tests (aniso_mcd_tukey_wgm / mean vs coord_median & best baseline) ---")
    for met in ["mean", "median", "p90", "p95", "gross_10mm", "normal_med_deg", "fold_relief_err_mm", "lumen_rad_err_mm"]:
        base_means = {b: piv_frame[met][b].dropna().mean() for b in BASELINES if b in piv_frame[met].columns}
        best_base = min(base_means, key=base_means.get)
        for ours_m in ["aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean"]:
            a_f = piv_frame[met][ours_m].values
            c_f = piv_frame[met]["coord_median"].values
            b_f = piv_frame[met][best_base].values
            ok_c = np.isfinite(a_f) & np.isfinite(c_f)
            ok_b = np.isfinite(a_f) & np.isfinite(b_f)
            diff_c = a_f[ok_c] - c_f[ok_c]
            diff_b = a_f[ok_b] - b_f[ok_b]
            w_c = int((diff_c < 0).sum())
            w_b = int((diff_b < 0).sum())
            p_c = float(stats.wilcoxon(a_f[ok_c], c_f[ok_c]).pvalue) if np.any(diff_c != 0) else 1.0
            p_b = float(stats.wilcoxon(a_f[ok_b], b_f[ok_b]).pvalue) if np.any(diff_b != 0) else 1.0
            ci_c = boot_ci(diff_c)
            a_s = piv_seq[met][ours_m].values
            c_s = piv_seq[met]["coord_median"].values
            ok_s = np.isfinite(a_s) & np.isfinite(c_s)
            w_s = int((a_s[ok_s] < c_s[ok_s]).sum())
            print(f"  {met:18s} | {ours_m[10:]:10s} vs med: Δ={diff_c.mean():+.4f} [{ci_c[0]:+.4f},{ci_c[1]:+.4f}] fr={w_c}/{int(ok_c.sum())} seq={w_s}/{int(ok_s.sum())} p={p_c:.2e} | vs best({best_base:12s}): Δ={diff_b.mean():+.4f} fr={w_b}/{int(ok_b.sum())} p={p_b:.2e}")

    print("\n--- Clinical Failure Regimes (POOLED) ---")
    for reg in ["specular", "fold_edge", "deep_lumen"]:
        pr = df[(df["backbone"] == bb) & (df["seq"] == "POOLED") & (df["regime"] == reg)].set_index("method")
        if len(pr) == 0:
            continue
        print(f"  Regime: {reg} (n={int(pr.iloc[0]['n'])})")
        for m in ["conf_mean", "coord_median", "wgm", "huber", "ransac", "aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean"]:
            if m in pr.index:
                r = pr.loc[m]
                print(f"    {m:22s}: mean={r['mean']:7.3f} med={r['median']:7.3f} p90={r['p90']:7.3f} p95={r['p95']:7.3f} >10mm={r['gross_10mm']*100:6.2f}%")
