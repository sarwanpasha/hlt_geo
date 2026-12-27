import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOCAL = os.path.join(_ROOT, "results", "job15")

# Global large-font publication styling
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 15,
    "axes.labelweight": "bold",
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12.5,
    "legend.title_fontsize": 13,
    "figure.titlesize": 18,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ============================================================
# FIGURE 1: Job 15A C3VDv2 Clinical Colonoscopy
# ============================================================
df15a = pd.read_csv(f"{LOCAL}/results_job15a_c3vdv2.csv")

fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

# Panel (a): Error across clinical regimes per backbone (comparing key methods)
ax = axes[0]
regimes = ["all", "specular", "fold_edge", "deep_lumen"]
reg_labels = ["All Pixels", "Specular\nGlare", "Haustral\nFold Edge", "Deep\nLumen"]
backbones = ["mast3r", "dust3r", "vggt"]
bb_labels = {"mast3r": "MASt3R", "dust3r": "DUSt3R", "vggt": "VGGT-1B"}
bb_colors = {"mast3r": "#1f77b4", "dust3r": "#ff7f0e", "vggt": "#2ca02c"}

x = np.arange(len(regimes))
w = 0.25
for i, bb in enumerate(backbones):
    vals_ours = []
    vals_med = []
    vals_cm = []
    for reg in regimes:
        sub = df15a[(df15a["backbone"] == bb) & (df15a["seq"] == "POOLED") & (df15a["regime"] == reg)].set_index("method")
        vals_ours.append(sub.loc["aniso_mcd_tukey_mean", "mean"])
        vals_med.append(sub.loc["coord_median", "mean"])
        vals_cm.append(sub.loc["conf_mean", "mean"])
    bars = ax.bar(x + (i - 1) * w, vals_ours, width=w * 0.92, color=bb_colors[bb], alpha=0.88,
                  label=f"{bb_labels[bb]} (Ours: Tukey-Mean)", edgecolor="black", linewidth=0.8)
    # Overlay coord_median as dark diamond markers
    ax.scatter(x + (i - 1) * w, vals_med, color="black", marker="D", s=48, zorder=5,
               label="Coord. Median" if i == 0 else None)
    for b_rect, v in zip(bars, vals_ours):
        ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.45, f"{v:.1f}",
                ha="center", va="bottom", fontsize=12, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(reg_labels)
ax.set_ylabel("Pooled 3D Mucosal Error (mm)")
ax.set_ylim(0, 34.5)
ax.set_title("(a) C3VDv2 Error by Clinical Regime (Parity Across Aggregators)", pad=12)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", frameon=True, framealpha=0.92)

# Panel (b): Paired difference (Ours - Coord. Median) with 95% bootstrap CI across 72 frames
ax2 = axes[1]
def boot_ci(diff, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(np.mean(diff)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

metrics_b = [("mean", "Mean Err"), ("p90", "P90 Tail"), ("p95", "P95 Tail")]
y_pos = []
y_labels = []
means_b, lo_b, hi_b, cols_b, pvals_b = [], [], [], [], []
idx_y = 0
for bb in backbones:
    sub = df15a[(df15a["backbone"] == bb) & (df15a["seq"] != "POOLED") & (df15a["regime"] == "all")]
    piv = sub.pivot_table(index=["seq", "win", "ref_idx"], columns="method", values=["mean", "p90", "p95"])
    for mkey, mlabel in metrics_b:
        a = piv[mkey]["aniso_mcd_tukey_wgm"].values
        c = piv[mkey]["coord_median"].values
        diff = a - c
        mu, lo, hi = boot_ci(diff)
        pv = float(stats.wilcoxon(a, c).pvalue)
        y_pos.append(idx_y)
        y_labels.append(f"{bb_labels[bb]} {mlabel}")
        means_b.append(mu); lo_b.append(mu - lo); hi_b.append(hi - mu)
        cols_b.append(bb_colors[bb])
        pvals_b.append(pv)
        idx_y += 1
    idx_y += 0.5

ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.5, zorder=2)
for yp, mu, lo, hi, col, pv in zip(y_pos, means_b, lo_b, hi_b, cols_b, pvals_b):
    ax2.errorbar(mu, yp, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col,
                 elinewidth=2.8, capsize=6, markersize=8.5, zorder=4)
    sig = "*" if pv < 0.05 else ""
    txt_x = mu + hi + 0.008
    ax2.text(txt_x, yp, f"{mu:+.3f} (p={pv:.2g}){sig}", va="center", ha="left", fontsize=11.5, fontweight="bold" if sig else "normal")

ax2.set_yticks(y_pos)
ax2.set_yticklabels(y_labels)
ax2.invert_yaxis()
ax2.set_xlabel("Paired Δ Error: Ours (Tukey-WGM) − Median (mm)\n(← Ours Better | Median Better →)")
ax2.set_xlim(-0.11, 0.29)
ax2.set_title("(b) Paired Difference vs. Median (n=72 Frames, 95% CI)", pad=12)
ax2.grid(axis="x", linestyle="--", alpha=0.35)

fig.suptitle("Job 15A: C3VDv2 Clinical Colonoscopy 3D Reconstruction (8 Sequences, 72 Frames)", y=1.01)
plt.tight_layout()
plt.savefig(f"{LOCAL}/fig_job15a_c3vdv2_clinical.png", dpi=220, bbox_inches="tight")
plt.savefig(f"{LOCAL}/fig_job15a_c3vdv2_clinical.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# FIGURE 2: Job 15B Straw3D-Freshness 4D Biological Senescence
# ============================================================
with open(f"{LOCAL}/summary_job15b_straw3d.json") as f:
    s15b = json.load(f)

fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.4))

# Panel (a): 3D Reconstruction Mean & Median Error across backbones
ax = axes[0]
methods_show = [
    ("conf_mean", "Conf. Mean", "#7f7f7f"),
    ("coord_median", "Coord. Median", "#2b2b2b"),
    ("huber", "Huber", "#9467bd"),
    ("aniso_mcd_tukey_mean", "Ours (Tukey-Mean)", "#d62728"),
    ("aniso_mcd_tukey_wgm", "Ours (Tukey-WGM)", "#e377c2"),
]
x = np.arange(len(backbones))
w = 0.16
for j, (mk, ml, col) in enumerate(methods_show):
    vals = [s15b["backbones"][bb]["pooled_3d"][mk]["mean"] * 100.0 for bb in backbones]
    bars = ax.bar(x + (j - 2) * w, vals, width=w * 0.92, color=col, label=ml, edgecolor="black", linewidth=0.7)
    for b_rect, v in zip(bars, vals):
        if mk in ("conf_mean", "coord_median", "aniso_mcd_tukey_mean"):
            ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.12, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=10.5, rotation=90)

ax.set_xticks(x)
ax.set_xticklabels([bb_labels[b] for b in backbones])
ax.set_ylabel("Mean 3D Error (% of GT Diag)")
ax.set_ylim(0, 7.9)
ax.set_title("(a) 3D Accuracy vs. Cobot GT Mesh\n(123 Scans, N=9 Wide-Baseline Views)", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=11.5)

# Panel (b): Day 1 -> Day 3 Biological Senescence Dynamics (n=41 berries)
ax = axes[1]
# Compare GT Cobot vs MASt3R / DUSt3R / VGGT (Ours Tukey-Mean vs Coord Median)
cats = ["GT Weight", "GT Cobot\n3D Mesh", "MASt3R\n(Ours)", "DUSt3R\n(Ours)", "VGGT-1B\n(Ours)"]
vol_chg = [
    -29.07,
    -14.96,
    s15b["backbones"]["mast3r"]["bio_findings"]["aniso_mcd_tukey_mean"]["longit_vol_d1_d3"]["pct_change"],
    s15b["backbones"]["dust3r"]["bio_findings"]["aniso_mcd_tukey_mean"]["longit_vol_d1_d3"]["pct_change"],
    s15b["backbones"]["vggt"]["bio_findings"]["aniso_mcd_tukey_mean"]["longit_vol_d1_d3"]["pct_change"],
]
rough_chg = [
    0.0,
    31.41,
    s15b["backbones"]["mast3r"]["bio_findings"]["aniso_mcd_tukey_mean"]["longit_rough_d1_d3"]["pct_change"],
    s15b["backbones"]["dust3r"]["bio_findings"]["aniso_mcd_tukey_mean"]["longit_rough_d1_d3"]["pct_change"],
    s15b["backbones"]["vggt"]["bio_findings"]["aniso_mcd_tukey_mean"]["longit_rough_d1_d3"]["pct_change"],
]
x2 = np.arange(len(cats))
w2 = 0.36
b1 = ax.bar(x2 - w2/2, vol_chg, width=w2, color="#1f77b4", edgecolor="black", linewidth=0.8, label="Volume / Weight Change (%)")
b2 = ax.bar(x2[1:] + w2/2, rough_chg[1:], width=w2, color="#ff7f0e", edgecolor="black", linewidth=0.8, label="Surface Roughness Change (%)")
ax.axhline(0, color="black", linewidth=1.2)
for rect, v in zip(b1, vol_chg):
    ax.text(rect.get_x() + rect.get_width()/2, v - 1.8, f"{v:+.1f}%", ha="center", va="top", fontsize=11.5, fontweight="bold", color="#104e8b")
for rect, v in zip(b2, rough_chg[1:]):
    ax.text(rect.get_x() + rect.get_width()/2, v + 1.5, f"{v:+.1f}%", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#b35900")

ax.set_xticks(x2)
ax.set_xticklabels(cats, fontsize=12)
ax.set_ylabel("Day 1 → Day 3 Change (%)")
ax.set_ylim(-38, 68)
ax.set_title("(b) 4D Senescence Tracking (n=41 Berries)\nAll p < 0.03 (Vol) & p < 10⁻⁴ (Roughness)", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=11.5)

# Panel (c): Biological Trait Fidelity & Fresh vs Rotten AUROC (Ours vs Median vs Conf Mean)
ax = axes[2]
traits = ["Vol vs GT\n(Pearson r)", "A/V vs GT\n(Pearson r)", "Fresh vs Rotten\nRough. AUROC"]
x3 = np.arange(len(traits))
w3 = 0.25
# Use VGGT (best biological backbone) comparing conf_mean, coord_median, aniso_mcd_tukey_mean
m_comp = [
    ("conf_mean", "Conf. Mean", "#7f7f7f"),
    ("coord_median", "Coord. Median", "#2b2b2b"),
    ("aniso_mcd_tukey_mean", "Ours (Tukey-Mean)", "#d62728"),
]
bf_v = s15b["backbones"]["vggt"]["bio_findings"]
for j, (mk, ml, col) in enumerate(m_comp):
    vals = [
        bf_v[mk]["vol_vs_gt"]["r"],
        bf_v[mk]["av_vs_gt"]["r"],
        bf_v[mk]["fresh_vs_rotten_rough"]["auroc"],
    ]
    bars = ax.bar(x3 + (j - 1) * w3, vals, width=w3 * 0.92, color=col, label=ml, edgecolor="black", linewidth=0.8)
    for rect, v in zip(bars, vals):
        y_off = 0.018 if j != 1 else 0.052
        ax.text(rect.get_x() + rect.get_width()/2, v + y_off, f"{v:.3f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold")

ax.set_xticks(x3)
ax.set_xticklabels(traits)
ax.set_ylabel("Correlation (r) / AUROC")
ax.set_ylim(0, 1.10)
ax.set_title("(c) VGGT-1B Biological Trait Recovery\n(Parity Across Aggregators)", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=11.5)

fig.suptitle("Job 15B: Straw3D-Freshness 4D Biological Phenotyping & Senescence (41 Berries × 3 Days)", y=1.02)
plt.tight_layout()
plt.savefig(f"{LOCAL}/fig_job15b_straw3d_senescence.png", dpi=220, bbox_inches="tight")
plt.savefig(f"{LOCAL}/fig_job15b_straw3d_senescence.pdf", bbox_inches="tight")
plt.close(fig)
print("Saved all 4 figure files successfully.")
