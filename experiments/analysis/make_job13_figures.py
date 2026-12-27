import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.titleweight": "bold",
    "axes.labelsize": 16,
    "axes.labelweight": "bold",
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "figure.titlesize": 20,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DIR = os.path.join(_ROOT, "results", "job13")
with open(f"{DIR}/summary_job13b_full.json") as f:
    S = json.load(f)

# ==============================================================================
# FIGURE 1: Natural Hard-Regime Pointmap P90 (28 scenes) + VGGT Stride Breakdown
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

bbs = ["mast3r", "dust3r", "vggt_wp", "vggt_dep"]
bb_labels = ["MASt3R\n(28 scenes)", "DUSt3R\n(28 scenes)", "VGGT-1B\n(world pts)", "VGGT-1B\n(depth+cam)"]
methods_f1 = [
    ("coord_median", "Coord. Median", "#34495e"),
    ("huber", "Huber (0% bdp)", "#95a5a6"),
    ("aniso_mcd_tukey_wgm", "Aniso-MCD WGM (ours)", "#c0392b"),
    ("fast_skip_aniso_mean", "Fast-Skip Aniso Mean (ours)", "#e67e22"),
    ("geom_aniso_mean", "Geom-Aniso Mean (ours)", "#2980b9"),
]
x = np.arange(len(bbs))
w = 0.16
for idx, (m, lbl, col) in enumerate(methods_f1):
    vals = []
    for bb in bbs:
        sc = S["pointmap"][bb]
        vals.append(np.mean([sc[s]["all"][m]["p90"] for s in sc]) * 100.0)
    offset = (idx - (len(methods_f1) - 1) / 2.0) * w
    bars = ax1.bar(x + offset, vals, width=w * 0.92, label=lbl, color=col, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", rotation=90)

ax1.set_xticks(x)
ax1.set_xticklabels(bb_labels, fontsize=14.5, fontweight="bold")
ax1.set_ylabel("Mean P90 3D Error (cm)  [lower is better]")
ax1.set_title("(A) Natural Hard-Regime Pointmap P90 (28 Disjoint Scenes)")
ax1.set_ylim(0, 108)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="upper left", frameon=True, ncol=2, fontsize=12.5)
ax1.annotate("VGGT: Geom-Aniso beats\nCoord. Median by -4.4 to -4.7 cm\n(21/28 scenes, p <= 0.0006)",
             xy=(3.15, 55), xytext=(1.85, 70),
             fontsize=12.5, fontweight="bold", color="#1b4f72",
             bbox=dict(boxstyle="round,pad=0.35", fc="#ebf5fb", ec="#2980b9", lw=1.2),
             arrowprops=dict(arrowstyle="->", color="#2980b9", lw=1.8))

# Panel B: VGGT-1B (depth+cam) per-regime P90 breakdown
regs = [
    ("wb_s20", "7-Scenes\nStride 20"),
    ("wb_s40", "7-Scenes\nStride 40"),
    ("wb_s60", "7-Scenes\nStride 60"),
    ("tum_notex", "TUM\nLow-Tex"),
    ("tum_dyn", "TUM\nDynamic"),
]
def get_reg(tag):
    if tag.startswith("7scenes_"): return "wb_" + tag.split("_")[-1]
    if "walking" in tag: return "tum_dyn"
    if "notex" in tag: return "tum_notex"
    return "tum_std"

sc_v = S["pointmap"]["vggt_dep"]
xr = np.arange(len(regs))
m_f1b = [
    ("coord_median", "Coord. Median", "#34495e"),
    ("aniso_mcd_tukey_wgm", "Aniso-MCD WGM", "#c0392b"),
    ("fast_skip_aniso_mean", "Fast-Skip Mean", "#e67e22"),
    ("geom_aniso_mean", "Geom-Aniso Mean", "#2980b9"),
]
wb = 0.19
for idx, (m, lbl, col) in enumerate(m_f1b):
    vals = []
    for rk, _ in regs:
        rs = [s for s in sc_v if get_reg(s) == rk]
        vals.append(np.mean([sc_v[s]["all"][m]["p90"] for s in rs]) * 100.0)
    offset = (idx - (len(m_f1b) - 1) / 2.0) * wb
    bars = ax2.bar(xr + offset, vals, width=wb * 0.92, label=lbl, color=col, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", rotation=90)

ax2.set_xticks(xr)
ax2.set_xticklabels([rl for _, rl in regs], fontsize=13.5, fontweight="bold")
ax2.set_ylabel("Mean P90 3D Error (cm)  [lower is better]")
ax2.set_title("(B) VGGT-1B (Depth+Cam) P90 by Natural Hard Regime")
ax2.set_ylim(0, 152)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="upper left", frameon=True)

plt.tight_layout(pad=2.0)
for ext in ("png", "pdf"):
    plt.savefig(f"{DIR}/fig_job13_pointmap_tail.{ext}", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 2: Downstream Reconstruction (Chamfer across 4 backbones + VGGT per-scene F@5cm gain)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

m_ds = [
    ("coord_median", "Coord. Median", "#34495e"),
    ("huber", "Huber", "#95a5a6"),
    ("ransac", "RANSAC", "#7f8c8d"),
    ("core_ft_mean", "Core-FT Mean", "#16a085"),
    ("fast_skip_aniso_wgm", "Fast-Skip WGM (ours)", "#e67e22"),
    ("aniso_mcd_tukey_wgm", "Aniso-MCD WGM (ours)", "#c0392b"),
]
x = np.arange(len(bbs))
wd = 0.135
for idx, (m, lbl, col) in enumerate(m_ds):
    vals = []
    for bb in bbs:
        ds = S["downstream"][bb]
        vals.append(np.mean([ds[s][m]["chamfer"] for s in ds]) * 100.0)
    offset = (idx - (len(m_ds) - 1) / 2.0) * wd
    bars = ax1.bar(x + offset, vals, width=wd * 0.9, label=lbl, color=col, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold", rotation=90)

ax1.set_xticks(x)
ax1.set_xticklabels(["MASt3R\n(12 scenes)", "DUSt3R\n(12 scenes)", "VGGT-1B\n(world pts)", "VGGT-1B\n(depth+cam)"], fontsize=14, fontweight="bold")
ax1.set_ylabel("Mean Chamfer Distance (cm)  [lower is better]")
ax1.set_title("(A) Downstream 3D Reconstruction Chamfer (12 Hard Scenes)")
ax1.set_ylim(0, 17.8)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="upper right", frameon=True, ncol=2)
ax1.annotate("Aniso-MCD WGM beats ALL baselines\non VGGT: 6.17 vs 6.92 cm (wp)\n5.98 vs 6.61 cm (dep), 11/12, p=0.001",
             xy=(3.35, 6.8), xytext=(1.68, 10.2),
             fontsize=12.5, fontweight="bold", color="#78281f",
             bbox=dict(boxstyle="round,pad=0.35", fc="#fdedec", ec="#c0392b", lw=1.2),
             arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8))

# Panel B: Per-scene F@5cm gain (Aniso-MCD WGM - Coord. Median) on VGGT_WP and VGGT_DEP
ds_wp = S["downstream"]["vggt_wp"]
ds_dp = S["downstream"]["vggt_dep"]
scenes12 = sorted(ds_wp.keys(), key=lambda s: (ds_dp[s]["aniso_mcd_tukey_wgm"]["fscore_5cm"] - ds_dp[s]["coord_median"]["fscore_5cm"]))
short_names = [s.replace("7scenes_", "7S-").replace("tum_", "TUM-").replace("_s40", " (s40)").replace("_test", "") for s in scenes12]
g_wp = [(ds_wp[s]["aniso_mcd_tukey_wgm"]["fscore_5cm"] - ds_wp[s]["coord_median"]["fscore_5cm"]) * 100.0 for s in scenes12]
g_dp = [(ds_dp[s]["aniso_mcd_tukey_wgm"]["fscore_5cm"] - ds_dp[s]["coord_median"]["fscore_5cm"]) * 100.0 for s in scenes12]

y = np.arange(len(scenes12))
h = 0.36
ax2.barh(y - h / 2, g_wp, height=h, label="VGGT world_points (12/12 wins, +2.35 pp, p=0.0005)", color="#e74c3c", edgecolor="black", linewidth=0.8)
ax2.barh(y + h / 2, g_dp, height=h, label="VGGT depth+cam (11/12 wins, +2.45 pp, p=0.0010)", color="#2980b9", edgecolor="black", linewidth=0.8)
ax2.axvline(0, color="black", linewidth=1.3)
ax2.set_yticks(y)
ax2.set_yticklabels(short_names, fontsize=13, fontweight="bold")
ax2.set_xlabel("F-Score@5cm Gain vs. Coord. Median (percentage points)")
ax2.set_title("(B) Per-Scene VGGT F@5cm Gain: Aniso-MCD WGM vs. Median")
ax2.grid(axis="x", linestyle="--", alpha=0.35)
ax2.legend(loc="lower right", frameon=True, fontsize=12)

plt.tight_layout(pad=2.0)
for ext in ("png", "pdf"):
    plt.savefig(f"{DIR}/fig_job13_downstream_recon.{ext}", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 3: Compiled GPU Speed Benchmark (N=5/10/20 + p_act scaling at N=10)
# ==============================================================================
rows = []
with open(f"{DIR}/results_job13_speed.csv") as f:
    for r in csv.DictReader(f):
        rows.append(r)

def get_ms(N, p_act, method):
    for r in rows:
        if int(r["N"]) == N and abs(float(r["p_act"]) - p_act) < 1e-6 and r["method"] == method:
            return float(r["median_ms"])
    return np.nan

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

Ns = [5, 10, 20]
p_ref = {5: 0.25, 10: 0.30, 20: 0.25}
sp_methods = [
    ("coord_median", "Coord. Median (sort)", "#2c3e50"),
    ("compiled_skip30_mean", "Compiled Skip-3.0 Mean", "#27ae60"),
    ("compiled_skip30_wgm", "Compiled Skip-3.0 WGM", "#16a085"),
    ("compiled_full_mean", "Compiled Full Mean", "#2980b9"),
    ("compiled_full_wgm", "Compiled Full WGM", "#c0392b"),
    ("job12_aniso_wgm", "Prev. Eager WGM (job12)", "#7f8c8d"),
]
xn = np.arange(len(Ns))
ws = 0.135
for idx, (m, lbl, col) in enumerate(sp_methods):
    vals = [get_ms(N, p_ref[N], m) for N in Ns]
    offset = (idx - (len(sp_methods) - 1) / 2.0) * ws
    bars = ax1.bar(xn + offset, vals, width=ws * 0.9, label=lbl, color=col, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.2f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", rotation=90)

ax1.set_yscale("log")
ax1.set_xticks(xn)
ax1.set_xticklabels(["N = 5 views\n(p_act = 25%)", "N = 10 views\n(p_act = 30%)", "N = 20 views\n(p_act = 25%)"], fontsize=14, fontweight="bold")
ax1.set_ylabel("GPU Runtime per 512x384 Frame (ms, log scale)")
ax1.set_title("(A) Full-Image GPU Runtime on GH200 (196,608 px)")
ax1.set_ylim(0.25, 750)
ax1.grid(axis="y", which="both", linestyle="--", alpha=0.35)
ax1.legend(loc="upper left", frameon=True, ncol=2, fontsize=12)

# Panel B: Active-pixel fraction scaling at N=10
p_acts = [0.15, 0.30, 0.50, 1.00]
for m, lbl, col, mk, ls in [
    ("compiled_skip30_mean", "Compiled Skip-3.0 Mean", "#27ae60", "o", "-"),
    ("compiled_skip30_wgm", "Compiled Skip-3.0 WGM", "#16a085", "s", "-"),
    ("compiled_full_mean", "Compiled Full Mean (no skip)", "#2980b9", "^", "--"),
    ("compiled_full_wgm", "Compiled Full WGM (no skip)", "#c0392b", "D", "--"),
    ("coord_median", "Coord. Median (sort: 0.49 ms)", "#2c3e50", "x", ":"),
]:
    ys = [get_ms(10, p, m) for p in p_acts]
    ax2.plot([p * 100 for p in p_acts], ys, marker=mk, linestyle=ls, linewidth=2.8, markersize=10, label=lbl, color=col)
    if m != "coord_median":
        ax2.text(101.5, ys[-1], f"{ys[-1]:.2f} ms", va="center", fontsize=12, fontweight="bold", color=col)

ax2.axhline(0.906, color="#7f8c8d", linestyle="-.", linewidth=1.8, label="Job12 torch.median (0.91 ms)")
ax2.set_xlabel("Corrupted / Active Pixel Fraction p_act (%) at N = 10")
ax2.set_ylabel("GPU Runtime per 512x384 Frame (ms)")
ax2.set_title("(B) Skip-Gate vs. Full Compiled Scaling (N = 10, GH200)")
ax2.set_xlim(10, 118)
ax2.set_ylim(0, 10.8)
ax2.grid(True, linestyle="--", alpha=0.35)
ax2.legend(loc="upper left", frameon=True, fontsize=12)

plt.tight_layout(pad=2.0)
for ext in ("png", "pdf"):
    plt.savefig(f"{DIR}/fig_job13_compiled_speed.{ext}", dpi=300, bbox_inches="tight")
plt.close()

print("Generated all 3 figures (png + pdf) cleanly!")
