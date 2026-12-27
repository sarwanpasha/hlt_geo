import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 18,
    "axes.titleweight": "bold",
    "axes.labelsize": 16,
    "axes.labelweight": "bold",
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13.5,
    "legend.framealpha": 0.92,
    "axes.linewidth": 1.3,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.9,
})

JOB6_DIR = os.path.join(_ROOT, "results", "job6")
JOB6B_DIR = os.path.join(_ROOT, "results", "job6b")

# 1. Reviewer 2 Breakdown (1x3 with shared bottom legend)
with open(os.path.join(JOB6B_DIR, "results_job6b_theory_fix.json")) as f:
    r6b = json.load(f)

bd = r6b["part1_breakdown"]
mults = sorted([int(k.replace("1e", "")) for k in bd["N5_k1"]["D=0.5"].keys()])

fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), dpi=220)
series_bd = [
    ("wgm_log", "WGM (DUSt3R L1)", ":", "#1f77b4"),
    ("gwgm_orig_f64_b4", r"Orig GWGM (f64, $\beta=4$)", "--", "#ff7f0e"),
    ("gwgm_orig_log_b4", r"Orig GWGM (log, $\beta=4$)", "-.", "#2ca02c"),
    ("gwgm_orig_log_b1.5", r"Orig GWGM (log, $\beta=1.5$)", "-.", "#d62728"),
    ("cgm_orig_log_b1.5", r"Orig CGM (log, $\beta=1.5$)", ":", "#9467bd"),
    ("tc_gwgm", "TC-GWGM (Ours)", "-", "#8c564b"),
    ("ft_mean", "FT-Mean (Ours)", "-", "#e377c2"),
    ("capped_tukey_wgm", "Capped Tukey-WGM (Ours)", "-", "#333333"),
]

handles, labels = [], []
for i, (ax, D) in enumerate(zip(axes, [0.5, 1.0, 2.0])):
    dk = f"D={D}"
    for m, lbl, sty, col in series_bd:
        ys = [max(bd["N5_k1"][dk][f"1e{lm}"][m]["median"], 1e-4) for lm in mults]
        lw = 3.2 if "Ours" in lbl else 2.2
        ms = 6.5 if "Ours" in lbl else 5.0
        line, = ax.plot(mults, ys, sty, color=col, label=lbl, linewidth=lw, marker="o", markersize=ms)
        if i == 0:
            handles.append(line)
            labels.append(lbl)
    h_out = ax.axhline(D, color="black", linestyle=":", linewidth=1.8, alpha=0.65, label="Outlier distance D")
    if i == 0:
        handles.append(h_out)
        labels.append("Outlier distance $D$")
    ax.set_yscale("log")
    ax.set_xlabel(r"Adversarial Confidence Multiplier ($\log_{10}$)")
    if i == 0:
        ax.set_ylabel("Median 3D Error (m, log scale)")
    ax.set_title(f"R2 Counterexample (N=5, k=1, D={D} m)")
    ax.grid(True)

fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.11), frameon=True, columnspacing=1.2, handlelength=2.4)
plt.tight_layout(rect=[0, 0.04, 1, 1])
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(JOB6B_DIR, f"fig_breakdown_r2_fixed.{ext}"), bbox_inches="tight")
plt.close(fig)

# 2. Fig. 2 Clean Rotation & Anisotropy Sweeps (2x2 with shared bottom legend)
sweeps = r6b["part2_fig2_diagnosis"]["well_separated_sweeps"]
angle_keys = sorted(sweeps["rot_sep6s_eps20"].keys(), key=lambda k: float(k))
angles = [float(k) for k in angle_keys]
ratio_keys = sorted(sweeps["aniso_sep6s_eps20"].keys(), key=lambda k: float(k))
ratios = [float(k) for k in ratio_keys]

fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=220)
plot_methods = [
    ("coord_median", r"Coord Median (non-$\mathrm{SO}(3)$)", "--", "#1f77b4"),
    ("gwgm_orig_b4", r"Orig GWGM ($\beta=4$)", "-.", "#ff7f0e"),
    ("tc_gwgm", "TC-GWGM (flat-top, cap=3)", ":", "#2ca02c"),
    ("ft_mean", "FT-Mean (flat-top, cap=3)", ":", "#d62728"),
    ("capped_tukey_mean", "Capped Tukey-Mean (cap=2)", "-", "#9467bd"),
    ("aniso_mcd_tukey_mean", "Aniso-MCD-Tukey-Mean (Ours)", "-", "#8c564b"),
]

handles2, labels2 = [], []
for row_i, (eps_tag, eps_lbl) in enumerate([("eps20", r"$\varepsilon=20\%$"), ("eps35", r"$\varepsilon=35\%$") ]):
    ax_r = axes[row_i, 0]
    ax_a = axes[row_i, 1]
    for m, lbl, sty, col in plot_methods:
        lw = 3.2 if "Ours" in lbl or "Tukey" in lbl else 2.2
        ms = 6.5 if "Ours" in lbl else 5.5
        lr, = ax_r.plot(angles, [sweeps[f"rot_sep6s_{eps_tag}"][str(a)]["metrics"][m]["median"] for a in angle_keys],
                        sty, color=col, label=lbl, linewidth=lw, marker="o", markersize=ms)
        ax_a.plot(ratios, [sweeps[f"aniso_sep6s_{eps_tag}"][str(r)]["metrics"][m]["median"] for r in ratio_keys],
                  sty, color=col, label=lbl, linewidth=lw, marker="s", markersize=ms)
        if row_i == 0:
            handles2.append(lr)
            labels2.append(lbl)
    ax_r.set_xlabel("3D Frame Rotation Angle (deg)")
    ax_r.set_ylabel("Median 3D Error (m)")
    ax_r.set_title(rf"Rotation Sweep ($D=6\sigma_{{\mathrm{{ray}}}}$, {eps_lbl}, ratio=10)")
    ax_r.grid(True)

    ax_a.set_xlabel(r"Oblique-Ray Anisotropy Ratio ($\sigma_{\mathrm{ray}} / \sigma_{\perp}$)")
    ax_a.set_ylabel("Median 3D Error (m)")
    ax_a.set_title(rf"Anisotropy Sweep ($D=6\sigma_{{\mathrm{{ray}}}}$, {eps_lbl}, angle=$35^\circ$)")
    ax_a.grid(True)

fig.legend(handles2, labels2, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), frameon=True, columnspacing=1.5, handlelength=2.6)
plt.tight_layout(rect=[0, 0.03, 1, 1], h_pad=2.2, w_pad=2.0)
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(JOB6B_DIR, f"fig2_diagnosis_clean.{ext}"), bbox_inches="tight")
plt.close(fig)

# 3. Lemma 1 Divergence (1x2)
with open(os.path.join(JOB6_DIR, "results_theory_cpu.json")) as f:
    r6 = json.load(f)

curve = r6["exp2_lemma1"]["curve"]
es = [r["eps"] for r in curve]
a_m = [r["anchor_shift_mean"] for r in curve]
s_m = [r["scale_s_mean"] for r in curve]
inv_sq = [r["inv_sqrt_half_minus_eps"] for r in curve]

fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.0), dpi=220)
axes[0].plot(es, a_m, "o-", linewidth=3.0, markersize=7, label=r"Empirical Anchor Shift $\|m_0 - \mu\|$")
axes[0].plot(es, s_m, "s-", linewidth=3.0, markersize=7, label=r"Empirical MAD Scale $s(\varepsilon)$")
axes[0].plot(es, [e / (1 - e) for e in es], "--", linewidth=2.5, color="gray", label=r"Old Claim: $\varepsilon/(1-\varepsilon) \to 1$")
axes[0].set_xlabel(r"Contamination Fraction $\varepsilon$")
axes[0].set_ylabel(r"Magnitude (units of $\sigma$)")
axes[0].set_title(r"Lemma 1 Divergence as $\varepsilon \to 1/2$ ($N=4000, \mathbb{R}^3$)")
axes[0].legend(loc="upper left")
axes[0].grid(True)

axes[1].plot(inv_sq, a_m, "o-", linewidth=3.0, markersize=7, label=r"Anchor Shift $\|m_0 - \mu\|$")
axes[1].plot(inv_sq, s_m, "s-", linewidth=3.0, markersize=7, label=r"MAD Scale $s(\varepsilon)$")
axes[1].set_xlabel(r"$(1/2 - \varepsilon)^{-1/2}$")
axes[1].set_ylabel(r"Empirical Value (units of $\sigma$)")
axes[1].set_title(r"Exact Asymptotic Rate: $\Theta((1/2 - \varepsilon)^{-1/2})$")
axes[1].legend(loc="upper left")
axes[1].grid(True)

plt.tight_layout(w_pad=2.2)
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(JOB6_DIR, f"fig_exp2_lemma1.{ext}"), bbox_inches="tight")
plt.close(fig)

# 4. Runtime Scaling (ms)
rt = r6["exp4_fig3_runtime"]["per_set_ms"]
Ns = sorted([int(k) for k in rt.keys()])
bench_methods = [
    ("conf_mean", "Conf Mean"),
    ("coord_median", "Coord Median"),
    ("huber", "Huber"),
    ("wgm", "WGM (DUSt3R L1)"),
    ("ft_mean", "FT-Mean (Ours)"),
    ("gwgm_orig", "Orig GWGM"),
    ("tc_gwgm", "TC-GWGM (Ours)"),
    ("aniso_ft_mean", "Aniso-FT-Mean (Ours)"),
    ("ransac", "RANSAC"),
    ("cgm_orig", "Orig CGM"),
]

fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=220)
for m, lbl in bench_methods:
    if m not in rt[str(Ns[0])]:
        continue
    ys = [rt[str(N)][m] for N in Ns]
    lw = 3.2 if "Ours" in lbl else 2.2
    ms = 7.0 if "Ours" in lbl else 5.5
    ax.plot(Ns, ys, marker="o", linewidth=lw, markersize=ms, label=lbl)
ax.set_yscale("log")
ax.set_xlabel(r"Candidate Set Size $N$")
ax.set_ylabel("Per-Set Runtime (ms, log scale)")
ax.set_title("Runtime Scaling Across Aggregators (Single-Thread CPU)")
ax.grid(True)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.34), ncol=2, frameon=True, fontsize=12.5)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(JOB6_DIR, f"fig3_runtime_ms.{ext}"), bbox_inches="tight")
plt.close(fig)

print("Re-rendered all 4 figures successfully.")
