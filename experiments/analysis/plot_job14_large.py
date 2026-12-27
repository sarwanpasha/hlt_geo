"""Generate publication-quality LARGE-FONT figures (PNG + PDF) for Job 14 (Pillar 5 Interpretability)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
OUT_DIR = os.path.join(_ROOT, "results", "job14")
D = json.load(open(f"{OUT_DIR}/summary_job14.json"))

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 19,
    "axes.titleweight": "bold",
    "axes.labelsize": 17,
    "axes.labelweight": "bold",
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13.5,
    "figure.titlesize": 21,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
})

def save_both(fig, stem):
    fig.savefig(f"{OUT_DIR}/{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(f"{OUT_DIR}/{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf")

# =====================================================================
# FIG 1: Hallucination Detection Precision (Per-View, Overconf, 16x16 Region)
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(22, 6.8))

# Panel A: Per-View Hallucination AUPRC across backbones (7-Scenes + TUM)
ax = axes[0]
groups = [
    ("TUM\nMASt3R", "tum_all", "mast3r"),
    ("TUM\nDUSt3R", "tum_all", "dust3r"),
    ("TUM\nVGGT", "tum_all", "vggt"),
    ("7-Sc\nMASt3R", "7scenes_s20", "mast3r"),
    ("7-Sc\nDUSt3R", "7scenes_s20", "dust3r"),
    ("7-Sc\nVGGT", "7scenes_s20", "vggt"),
]
methods_a = [
    ("ours_est_res", "Ours (Est. Res.)", "#1b6ca8"),
    ("ours_metric_aniso", "Ours (Metric Aniso)", "#3caea3"),
    ("ours_gate_supp", "Ours (Sat. Gate, old)", "#a6cee3"),
    ("baseline_cm_res", "Coord-Med Res.", "#ed553b"),
    ("baseline_view_var_dist", "View Variance", "#f6d55c"),
    ("baseline_raw_inv_conf", "Raw Inv. Conf.", "#7f7f7f"),
]
x = np.arange(len(groups))
w = 0.13
for i, (mkey, mlab, col) in enumerate(methods_a):
    vals, lo, hi = [], [], []
    for _, grp, bb in groups:
        s = D["partA_multibackbone"][grp][bb]["detection"]["view_halluc"][mkey]["auprc"]
        vals.append(s["mean"])
        lo.append(max(0.0, s["mean"] - s["ci_lo"]))
        hi.append(max(0.0, s["ci_hi"] - s["mean"]))
    ax.bar(x + (i - 2.5) * w, vals, w, yerr=[lo, hi], capsize=2.5, label=mlab, color=col, edgecolor="black", linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels([g[0] for g in groups], fontsize=13)
ax.set_ylabel("AUPRC (Higher is Better)")
ax.set_ylim(0, 0.92)
ax.set_title("(a) Per-View Hallucination AUPRC")
ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=11.5)

# Panel B: Overconfident Hallucination (Top-50% Conf) AUPRC
ax = axes[1]
methods_b = [
    ("ours_overconf_u", "Ours ($\\tilde{c} \\cdot u$)", "#1b6ca8"),
    ("ours_overconf_gate", "Ours ($\\tilde{c}(1-g)$)", "#3caea3"),
    ("baseline_conf_x_cm_res", "$\\tilde{c} \\cdot$ CM Res.", "#ed553b"),
    ("baseline_cm_res", "CM Res.", "#f6d55c"),
    ("baseline_raw_inv_conf", "Raw Inv. Conf.", "#7f7f7f"),
]
w2 = 0.16
for i, (mkey, mlab, col) in enumerate(methods_b):
    vals, lo, hi = [], [], []
    for _, grp, bb in groups:
        s = D["partA_multibackbone"][grp][bb]["detection"]["view_overconf50_halluc"][mkey]["auprc"]
        vals.append(s["mean"])
        lo.append(max(0.0, s["mean"] - s["ci_lo"]))
        hi.append(max(0.0, s["ci_hi"] - s["mean"]))
    ax.bar(x + (i - 2.0) * w2, vals, w2, yerr=[lo, hi], capsize=2.5, label=mlab, color=col, edgecolor="black", linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels([g[0] for g in groups], fontsize=13)
ax.set_ylabel("AUPRC (Higher is Better)")
ax.set_ylim(0, 0.42)
ax.set_title("(b) Overconfident Hallucination AUPRC")
ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=11.5)

# Panel C: 16x16 Region-Level Hallucination AUPRC (MASt3R dense showcase)
ax = axes[2]
dense_scenes = [
    ("TUM\nLowTex", "tum_lowtex_nostruct_far"),
    ("7-Sc\nStairs", "7scenes_stairs_s20"),
    ("TUM\nWalkHalf", "tum_dynamic_walking_halfsphere"),
    ("TUM\nWalkXYZ", "tum_dynamic_walking_xyz"),
    ("Endo\nCutting", "endonerf_cutting_tissues_twice"),
    ("Endo\nPulling", "endonerf_pulling_soft_tissues"),
]
methods_c = [
    ("ours_est_res", "Ours (Est. Res.)", "#1b6ca8"),
    ("ours_metric_aniso", "Ours (Metric Aniso)", "#3caea3"),
    ("baseline_cm_res", "Coord-Med Res.", "#ed553b"),
    ("baseline_raw_inv_conf", "Raw Inv. Conf.", "#7f7f7f"),
]
xc = np.arange(len(dense_scenes))
w3 = 0.20
for i, (mkey, mlab, col) in enumerate(methods_c):
    vals = [D["partB_dense_spatial"]["mast3r"][s][ "region_detection"]["region_16x16_halluc"][mkey]["auprc"] for _, s in dense_scenes]
    bars = ax.bar(xc + (i - 1.5) * w3, vals, w3, label=mlab, color=col, edgecolor="black", linewidth=0.5)
    if i == 0:
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#1b6ca8")
ax.set_xticks(xc)
ax.set_xticklabels([s[0] for s in dense_scenes], fontsize=13)
ax.set_ylabel("AUPRC (Higher is Better)")
ax.set_ylim(0, 0.98)
ax.set_title("(c) 16×16 Region Hallucination (MASt3R)")
ax.legend(loc="upper right", ncol=1, frameon=True, fontsize=11.5)

fig.suptitle("High-Precision Natural Hallucination Detection Across Backbones & Regimes", y=1.02)
plt.tight_layout()
save_both(fig, "fig_job14_hallucination_detection")

# =====================================================================
# FIG 2: Backbone Failure-Mode Fingerprint & 3D Directional Gaussian NLL
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8))

# Panel A: Scatter of Ray Alignment |cos theta| vs Anisotropy Ratio lam1/lam2
ax = axes[0]
bb_style = {
    "mast3r": ("MASt3R (Pairwise Metric)", "#1b6ca8", "o"),
    "dust3r": ("DUSt3R (Pairwise)", "#ed553b", "s"),
    "vggt":   ("VGGT-1B (Joint Multi-View)", "#2ca02c", "^"),
}
reg_labels = [
    ("tum_static", "Static"),
    ("tum_dynamic", "Dynamic"),
    ("tum_low_texture", "Low-Tex"),
    ("7scenes_s20", "7Sc-WB"),
]
for bb, (blab, col, mk) in bb_style.items():
    xs, ys = [], []
    for rkey, rlab in reg_labels:
        fp = D["partA_multibackbone"][rkey][bb]["fingerprint"]
        cx = fp["cos_theta_mean"]["mean"]
        ly = fp["lam1_over_lam2_med"]["mean"]
        xs.append(cx); ys.append(ly)
        # Offset text cleanly
        dx, dy = 0.012, 0.35
        if bb == "dust3r" and rkey == "tum_static": dx, dy = -0.08, -0.95
        if bb == "mast3r" and rkey == "tum_static": dx, dy = -0.08, 0.55
        if bb == "mast3r" and rkey == "7scenes_s20": dx, dy = -0.08, 0.45
        if bb == "dust3r" and rkey == "7scenes_s20": dx, dy = -0.09, 0.45
        if bb == "dust3r" and rkey == "tum_dynamic": dx, dy = -0.045, -1.05
        if bb == "mast3r" and rkey == "tum_dynamic": dx, dy = -0.09, -0.95
        if bb == "mast3r" and rkey == "tum_low_texture": dx, dy = -0.11, -0.35
        if bb == "vggt" and rkey == "tum_static": dx, dy = -0.04, -0.85
        if bb == "vggt" and rkey == "tum_dynamic": dx, dy = -0.06, 0.45
        if bb == "vggt" and rkey == "tum_low_texture": dx, dy = 0.01, -0.80
        if bb == "vggt" and rkey == "7scenes_s20": dx, dy = 0.01, 0.45
        ax.annotate(rlab, (cx, ly), xytext=(cx + dx, ly + dy), fontsize=12.5, fontweight="bold", color=col)
    ax.scatter(xs, ys, s=180, color=col, marker=mk, edgecolors="black", linewidth=1.1, label=blab, zorder=4)

# Shaded regime regions
ax.axvspan(0.84, 1.01, ymin=0.28, ymax=0.98, color="#1b6ca8", alpha=0.07)
ax.text(0.845, 14.85, "1D Ray-Locked\nDepth Ambiguity", fontsize=13, color="#1b6ca8", fontweight="bold")
ax.axvspan(0.46, 0.72, ymin=0.04, ymax=0.26, color="#2ca02c", alpha=0.08)
ax.text(0.47, 3.6, "Near-Isotropic\nJoint Attention", fontsize=13, color="#2ca02c", fontweight="bold")

ax.set_xlim(0.45, 1.03)
ax.set_ylim(0.5, 16.0)
ax.set_xlabel("Principal Axis Ray Alignment |cos θ|")
ax.set_ylabel("Core Anisotropy Ratio λ₁ / λ₂")
ax.set_title("(a) Geometric Failure-Mode Fingerprint")
ax.legend(loc="upper left", frameon=True, fontsize=13)

# Panel B: 3D Directional Gaussian NLL (LOSO, lower is better)
ax = axes[1]
nll_groups = [
    ("TUM\nMASt3R", "tum_all", "mast3r"),
    ("7-Sc\nMASt3R", "7scenes_s20", "mast3r"),
    ("TUM\nDUSt3R", "tum_all", "dust3r"),
    ("7-Sc\nDUSt3R", "7scenes_s20", "dust3r"),
    ("TUM\nVGGT", "tum_all", "vggt"),
    ("7-Sc\nVGGT", "7scenes_s20", "vggt"),
]
cov_models = [
    ("ours_aniso_cov", "Ours Aniso Cov ($\\Sigma_{core}$)", "#1b6ca8"),
    ("iso_equal_trace", "Iso (Equal Trace)", "#ed553b"),
    ("sample_cov", "Unrobust Sample Cov", "#f6d55c"),
    ("backbone_conf_iso", "Backbone Conf. Iso", "#7f7f7f"),
]
xn = np.arange(len(nll_groups))
wn = 0.19
for i, (mkey, mlab, col) in enumerate(cov_models):
    vals, lo, hi = [], [], []
    for _, grp, bb in nll_groups:
        s = D["partA_multibackbone"][grp][bb]["directional_3d_nll"][mkey]["nll_3d"]
        vals.append(s["mean"])
        lo.append(max(0.0, s["mean"] - s["ci_lo"]))
        hi.append(max(0.0, s["ci_hi"] - s["mean"]))
    ax.bar(xn + (i - 1.5) * wn, vals, wn, yerr=[lo, hi], capsize=3, label=mlab, color=col, edgecolor="black", linewidth=0.6)
ax.axhline(0, color="black", linewidth=1.0)
ax.set_xticks(xn)
ax.set_xticklabels([g[0] for g in nll_groups], fontsize=13.5)
ax.set_ylabel("3D Directional Gaussian NLL (Lower is Better)")
ax.set_title("(b) Held-Out 3D Error Directional NLL (LOSO)")
ax.legend(loc="lower left", frameon=True, fontsize=12.5)

fig.suptitle("Backbone Geometric Fingerprints Explain Anisotropic Uncertainty Gains", y=1.02)
plt.tight_layout()
save_both(fig, "fig_job14_backbone_fingerprint")

# =====================================================================
# FIG 3: Sparsification Curves (VGGT & MASt3R) + 95% Ellipsoid Calibration
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.5))

# Panel A: Sparsification curves on 7-Scenes VGGT (where ours_sqrt_lam1 beats all!)
ax = axes[0]
sp_v = D["partA_multibackbone"]["7scenes_s20"]["vggt"]["sparsification"]
fracs = np.array(sp_v["ours_sqrt_lam1"]["fracs"]) * 100
ax.plot(fracs, sp_v["ours_sqrt_lam1"]["mean_oracle_curve"], "k--", linewidth=2.5, label="Oracle (Lower Bound)")
curve_specs = [
    ("ours_sqrt_lam1", "Ours $\\sqrt{\\lambda_1}$", "#1b6ca8", "-"),
    ("baseline_view_var", "View Variance", "#f6d55c", "-."),
    ("baseline_cm_res_mean", "Coord-Med Res.", "#ed553b", ":"),
    ("baseline_raw_inv_conf", "Raw Inv. Conf.", "#7f7f7f", "-"),
]
for key, lab, col, ls in curve_specs:
    ause = sp_v[key]["ause"]["mean"]
    ax.plot(fracs, sp_v[key]["mean_model_curve"], linestyle=ls, color=col, linewidth=2.8, label=f"{lab} (AUSE={ause:.3f})")
ax.set_xlabel("Pixels Removed by Uncertainty (%)")
ax.set_ylabel("Normalized Mean 3D Error")
ax.set_title("(a) Sparsification Curves (7-Scenes, VGGT-1B)")
ax.legend(loc="upper right", frameon=True, fontsize=13)

# Panel B: 95% 3D Ellipsoid Coverage Calibration Error |Cov95 - 95%|
ax = axes[1]
for i, (mkey, mlab, col) in enumerate(cov_models):
    vals = [D["partA_multibackbone"][grp][bb]["directional_3d_nll"][mkey]["coverage_95_err"]["mean"] * 100 for _, grp, bb in nll_groups]
    ax.bar(xn + (i - 1.5) * wn, vals, wn, label=mlab, color=col, edgecolor="black", linewidth=0.6)
ax.set_xticks(xn)
ax.set_xticklabels([g[0] for g in nll_groups], fontsize=13.5)
ax.set_ylabel("|95% Ellipsoid Coverage − 95%| (%) ↓")
ax.set_title("(b) 3D Uncertainty Calibration Error (LOSO)")
ax.legend(loc="upper right", frameon=True, fontsize=12.5)

fig.suptitle("Uncertainty Sparsification and 3D Ellipsoid Calibration", y=1.02)
plt.tight_layout()
save_both(fig, "fig_job14_sparsification_calibration")

# =====================================================================
# FIG 4: Spatial Per-View Attribution Showcase (3 Diverse Domains)
# =====================================================================
showcase = [
    ("TUM Dynamic (walking_xyz)", f"{OUT_DIR}/spatial_mast3r_tum_dynamic_walking_xyz.npz", "m", 0.6),
    ("7-Scenes Wide-Baseline (stairs)", f"{OUT_DIR}/spatial_mast3r_7scenes_stairs_s20.npz", "m", 0.6),
    ("TUM Low-Texture (nostruct_far)", f"{OUT_DIR}/spatial_mast3r_tum_lowtex_nostruct_far.npz", "m", 0.6),
]
fig, axes = plt.subplots(3, 4, figsize=(21, 13.5))
col_titles = [
    "Reference RGB View",
    "True 3D Error (Worst View $k^*$)",
    "Ours: Mahalanobis $u_{p,k^*}$",
    "Per-View Attribution Ranking ($K=15$)",
]
for r, (title, path, unit, ecap) in enumerate(showcase):
    z = np.load(path)
    rgb = z["rgb"]
    e_w = z["e_map_worst"]
    u_w = z["u_map_worst"]
    val = z["valid"]
    v_err = z["view_true_err"]
    v_u = z["view_our_u"]
    wk = int(z["worst_k"])

    axes[r, 0].imshow(rgb)
    axes[r, 0].set_ylabel(title, fontsize=15, fontweight="bold")
    axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])

    im1 = axes[r, 1].imshow(np.where(val, np.clip(e_w, 0, ecap), np.nan), cmap="turbo", vmin=0, vmax=ecap)
    axes[r, 1].set_xticks([]); axes[r, 1].set_yticks([])
    cb1 = plt.colorbar(im1, ax=axes[r, 1], fraction=0.046, pad=0.03)
    cb1.set_label(unit, fontsize=13)

    ucap = float(np.percentile(u_w[val], 97))
    im2 = axes[r, 2].imshow(np.where(val, np.clip(u_w, 0, ucap), np.nan), cmap="magma", vmin=0, vmax=ucap)
    axes[r, 2].set_xticks([]); axes[r, 2].set_yticks([])
    cb2 = plt.colorbar(im2, ax=axes[r, 2], fraction=0.046, pad=0.03)
    cb2.set_label("$u$", fontsize=13)

    ax4 = axes[r, 3]
    from scipy.stats import spearmanr
    rho = spearmanr(v_u, v_err).statistic
    ax4.scatter(v_u, v_err, s=110, color="#1b6ca8", edgecolors="black", linewidth=0.9, zorder=3)
    ax4.scatter([v_u[wk]], [v_err[wk]], s=190, color="#ed553b", marker="*", edgecolors="black", linewidth=1.0, zorder=5, label=f"Worst view $k^*$={wk}")
    # Fit trend line
    m_sl, b_ic = np.polyfit(v_u, v_err, 1)
    xs_l = np.linspace(v_u.min(), v_u.max(), 50)
    ax4.plot(xs_l, m_sl * xs_l + b_ic, "--", color="#555555", linewidth=1.8)
    ax4.text(0.05, 0.85, f"Spearman $\\rho$ = {rho:.3f}", transform=ax4.transAxes,
             fontsize=14, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
    ax4.set_xlabel("Mean Mahalanobis Residual $\\bar{u}_k$", fontsize=13.5)
    ax4.set_ylabel(f"True Mean Error ({unit})", fontsize=13.5)
    ax4.legend(loc="lower right", fontsize=12)

    if r == 0:
        for c in range(4):
            axes[0, c].set_title(col_titles[c], fontsize=17, fontweight="bold", pad=10)

fig.suptitle("Per-View & Spatial Hallucination Attribution Without Ground Truth (MASt3R)", y=1.01)
plt.tight_layout()
save_both(fig, "fig_job14_spatial_attribution")
