import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 9: Interpretability v2 across 5 domains (MASt3R reference-view candidate stacks, same setup as job5).
1. Decomposed attribution: pixel-level epistemic dispersion s (MAD) and anisotropic volume det(Sigma_core)^(1/6),
   combined risk s * (1 + mean(1 - g_i)); view-level overconfident hallucination attribution c_i * (1 - g_i).
2. Anisotropic ray alignment |cos theta| of the strict 50%-core principal axis with the viewing ray.
3. Selective prediction: risk-coverage curves and AURC.
4. Large-font figures (PNG + PDF).
"""
import os
import sys
import glob
import time
import traceback
import numpy as np
import torch
import cv2
from PIL import Image

BASE = HLTGEO_ROOT
add_external_paths()

import mast3r.utils.path_to_dust3r  # noqa
from mast3r.model import AsymmetricMASt3R

from experiments import run_job5_interpretability as J5
from hltgeo.exp_common import batched_ft_diagnostics
from hltgeo.round2_common import NEW_METHODS, run_methods, diag_numpy, save_json, save_summary_csv, set_large_fonts, save_fig, safe_auc

plt = set_large_fonts()
OUT_DIR = f"{RESULTS_ROOT}/job9"
os.makedirs(OUT_DIR, exist_ok=True)
W0, H0 = 640, 480
ALL = {}
ROWS = []
CURVES = {}


def flush():
    save_json(f"{OUT_DIR}/summary_job9.json", ALL)
    save_summary_csv(f"{OUT_DIR}/results_job9.csv", ROWS)


def analyze(domain, pts_stack, conf_stack, gt_depth, intr, unit, gross_thr, severe_thr, dev):
    K, Hs, Ws, _ = pts_stack.shape
    FX, FY, CX, CY = intr
    dm = cv2.resize(gt_depth, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
    fx, fy = FX * (Ws / float(W0)), FY * (Hs / float(H0))
    cx, cy = CX * (Ws / float(W0)), CY * (Hs / float(H0))
    yy, xx = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing="ij")
    valid = (dm > (5.0 if unit == "mm" else 0.05)) & (dm < (250.0 if unit == "mm" else 8.0))
    gt_pts = np.stack([(xx - cx) / fx * dm, (yy - cy) / fy * dm, dm], axis=-1)
    py, px = np.where(valid)
    X = pts_stack[:, py, px, :].transpose(1, 0, 2).astype(np.float64)
    w = np.maximum(conf_stack[:, py, px].T, 1e-6).astype(np.float64)
    gt = gt_pts[py, px]
    M = len(X)
    mask = np.ones(w.shape, bool)

    dg = diag_numpy(X, w, mask, device=dev, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm")
    with torch.no_grad():
        dft = batched_ft_diagnostics(torch.as_tensor(X, dtype=torch.float32, device=dev),
                                     torch.as_tensor(w, dtype=torch.float32, device=dev))
        g_ft = dft["gate_g"].cpu().numpy()
        s_ft = dft["scale_s"].cpu().numpy()
    preds = run_methods(X, w, mask, ["aniso_mcd_tukey_wgm", "core_ft_mean", "coord_median"], device=dev)

    per_err = np.linalg.norm(X - gt[:, None, :], axis=2)          # [M, K] view-level GT error
    fused_err = np.linalg.norm(preds["aniso_mcd_tukey_wgm"] - gt, axis=1)
    cm_fused_err = np.linalg.norm(preds["coord_median"] - gt, axis=1)
    cm_med = np.median(X, axis=1, keepdims=True)
    cm_res = np.linalg.norm(X - cm_med, axis=2)                    # [M, K]
    inv_conf = 1.0 / w

    s = dg["scale_s"]
    vol = dg["aniso_volume"]
    supp_rate = dg["supp_rate"]
    combined = s * (1.0 + supp_rate)
    pix_scores = {
        "ours_cluster_dispersion_s": s,
        "ours_aniso_volume": vol,
        "ours_combined_risk": combined,
        "ours_gate_suppression_rate": supp_rate,
        "ours_ft_scale_s": s_ft,
        "ours_jump_ratio": dg["jump_ratio"],
        "coord_median_residual_mean": cm_res.mean(axis=1),
        "raw_backbone_inv_conf_mean": inv_conf.mean(axis=1),
    }
    res = {"n_pixels": int(M), "n_views": int(K), "unit": unit, "gross_thr": gross_thr, "severe_thr": severe_thr}

    # ---- 1a. pixel-level error detection (labels from fused estimate error AND from mean view error)
    res["pixel_error_detection"] = {}
    for lname, e_pix in (("fused_aniso_mcd_error", fused_err), ("fused_coord_median_error", cm_fused_err),
                         ("mean_view_error", per_err.mean(axis=1))):
        res["pixel_error_detection"][lname] = {}
        for sev, thr in (("gross", gross_thr), ("severe", severe_thr)):
            y = e_pix > thr
            res["pixel_error_detection"][lname][sev] = {k: safe_auc(y, v) for k, v in pix_scores.items()}
            for k, v in res["pixel_error_detection"][lname][sev].items():
                ROWS.append({"domain": domain, "task": f"pixel_{lname}_{sev}", "signal": k, **v})
    # job5-style: residual/s (for comparison with the suppressed diagnostic)
    y_view_gross = (per_err > gross_thr).ravel()

    # ---- 1b. view-level overconfident hallucination
    c_top25 = w >= np.percentile(w, 75)
    rel_c = np.clip(w / np.median(w, axis=1, keepdims=True), 0, 20)
    view_scores = {
        "ours_overconf_attr_aniso_gate": (rel_c * (1.0 - dg["gate_g"])).ravel(),
        "ours_overconf_attr_ft_gate": (rel_c * (1.0 - g_ft)).ravel(),
        "ours_aniso_gate_suppression": (1.0 - dg["gate_g"]).ravel(),
        "raw_backbone_inv_conf": inv_conf.ravel(),
        "coord_median_view_residual": cm_res.ravel(),
        "conf_x_coord_median_view_residual": (rel_c * cm_res).ravel(),
    }
    res["view_level"] = {}
    for lname, y in (
        ("gross_error", y_view_gross),
        ("severe_error", (per_err > severe_thr).ravel()),
        ("overconfident_hallucination_gross", (c_top25 & (per_err > gross_thr)).ravel()),
        ("overconfident_hallucination_severe", (c_top25 & (per_err > severe_thr)).ravel()),
    ):
        res["view_level"][lname] = {k: safe_auc(y, v) for k, v in view_scores.items()}
        for k, v in res["view_level"][lname].items():
            ROWS.append({"domain": domain, "task": f"view_{lname}", "signal": k, **v})

    # ---- 2. anisotropic ray alignment
    ray = gt / (np.linalg.norm(gt, axis=1, keepdims=True) + 1e-12)
    cos_t = np.abs((dg["v1"] * ray).sum(axis=1))
    err_vec = preds["aniso_mcd_tukey_wgm"] - gt
    err_norm = np.linalg.norm(err_vec, axis=1) + 1e-12
    err_ray_align = np.abs((err_vec * ray).sum(axis=1)) / err_norm
    view_disp = X - np.median(X, axis=1, keepdims=True)
    # fraction of candidate dispersion energy along the ray
    along = ((view_disp * ray[:, None, :]).sum(axis=2)) ** 2
    tot = (view_disp ** 2).sum(axis=2) + 1e-12
    disp_ray_frac = along.sum(axis=1) / tot.sum(axis=1)
    gross_pix = fused_err > gross_thr
    res["ray_alignment"] = {
        "cos_theta_mean": float(np.mean(cos_t)),
        "cos_theta_median": float(np.median(cos_t)),
        "cos_theta_mean_gross_error_pixels": float(np.mean(cos_t[gross_pix])) if gross_pix.any() else None,
        "cos_theta_mean_accurate_pixels": float(np.mean(cos_t[~gross_pix])) if (~gross_pix).any() else None,
        "frac_pixels_cos_gt_0.8": float(np.mean(cos_t > 0.8)),
        "frac_pixels_cos_lt_0.5": float(np.mean(cos_t < 0.5)),
        "lam1_over_lam2_median": float(np.median(dg["lam1_over_lam2"])),
        "lam1_over_trace_median": float(np.median(dg["lam1_over_trace"])),
        "fused_error_ray_alignment_mean": float(np.mean(err_ray_align)),
        "fused_error_ray_alignment_mean_gross": float(np.mean(err_ray_align[gross_pix])) if gross_pix.any() else None,
        "candidate_dispersion_ray_fraction_mean": float(np.mean(disp_ray_frac)),
        "gross_pixel_rate": float(np.mean(gross_pix)),
        "spearman_cos_vs_fused_err": float(__import__("scipy").stats.spearmanr(cos_t, fused_err)[0]),
        "histogram_cos_theta": np.histogram(cos_t, bins=20, range=(0, 1))[0].tolist(),
        "histogram_cos_theta_gross": np.histogram(cos_t[gross_pix], bins=20, range=(0, 1), density=False)[0].tolist(),
    }
    ROWS.append({"domain": domain, "task": "ray_alignment", **{k: v for k, v in res["ray_alignment"].items() if not isinstance(v, list)}})

    # ---- 3. selective prediction (risk = fused aniso_mcd error; also coord-median fused error)
    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    dense_cov = np.linspace(0.5, 1.0, 51)[::-1]
    res["selective_prediction"] = {}
    curves = {}
    for target_name, e_t in (("fused_aniso_mcd_error", fused_err), ("fused_coord_median_error", cm_fused_err)):
        res["selective_prediction"][target_name] = {}
        for k, v in pix_scores.items():
            order = np.argsort(v, kind="stable")  # low risk first
            es = e_t[order]
            n = len(es)
            curve_med, curve_p90 = [], []
            for c in dense_cov:
                kk = max(1, int(round(c * n)))
                curve_med.append(float(np.median(es[:kk])))
                curve_p90.append(float(np.percentile(es[:kk], 90)))
            pts = {}
            for c in coverages:
                kk = max(1, int(round(c * n)))
                pts[f"{int(c*100)}%"] = {"median": float(np.median(es[:kk])), "p90": float(np.percentile(es[:kk], 90))}
            # AURC over coverage in [0.5, 1]: integrate median risk, normalized by coverage span
            aurc_med = float(np.trapezoid(curve_med[::-1], dense_cov[::-1]) / 0.5)
            aurc_p90 = float(np.trapezoid(curve_p90[::-1], dense_cov[::-1]) / 0.5)
            res["selective_prediction"][target_name][k] = {"coverage_points": pts, "aurc_median_50_100": aurc_med,
                                                           "aurc_p90_50_100": aurc_p90}
            ROWS.append({"domain": domain, "task": f"selective_{target_name}", "signal": k,
                         "aurc_median_50_100": aurc_med, "aurc_p90_50_100": aurc_p90,
                         **{f"median_at_{c}": pts[c]["median"] for c in pts},
                         **{f"p90_at_{c}": pts[c]["p90"] for c in pts}})
            if target_name == "fused_aniso_mcd_error":
                curves[k] = curve_med
    # oracle
    order = np.argsort(fused_err)
    es = fused_err[order]
    oracle = [float(np.median(es[:max(1, int(round(c * len(es))))])) for c in dense_cov]
    curves["oracle"] = oracle
    res["selective_prediction"]["oracle_aurc_median_50_100"] = float(np.trapezoid(oracle[::-1], dense_cov[::-1]) / 0.5)
    CURVES[domain] = {"cov": dense_cov.tolist(), "curves": curves, "unit": unit,
                      "cos": cos_t, "gross": gross_pix}
    return res


def make_figures():
    domains = list(CURVES.keys())
    if not domains:
        return
    # Fig 1: risk-coverage
    ncol = len(domains)
    fig, axes = plt.subplots(1, ncol, figsize=(6.2 * ncol, 6.4))
    axes = np.atleast_1d(axes)
    show = [("ours_cluster_dispersion_s", "Ours: dispersion s"), ("ours_aniso_volume", "Ours: aniso volume"),
            ("ours_combined_risk", "Ours: combined risk"), ("coord_median_residual_mean", "Coord-median residual"),
            ("raw_backbone_inv_conf_mean", "Backbone 1/conf"), ("oracle", "Oracle")]
    for ax, d in zip(axes, domains):
        C = CURVES[d]
        for k, lab in show:
            if k in C["curves"]:
                ax.plot(np.array(C["cov"]) * 100, C["curves"][k], label=lab, ls="--" if k == "oracle" else "-")
        ax.set_title(d.replace("_", " "), fontsize=16)
        ax.set_xlabel("Coverage (%)")
        ax.set_ylabel(f"Median 3D error ({C['unit']})")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(show), bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Selective prediction: risk-coverage curves")
    plt.tight_layout()
    save_fig(fig, f"{OUT_DIR}/fig_job9_risk_coverage_aurc")

    # Fig 2: view-level overconfident hallucination AUROC / AUPRC
    sigs = ["ours_overconf_attr_aniso_gate", "ours_overconf_attr_ft_gate", "coord_median_view_residual",
            "conf_x_coord_median_view_residual", "raw_backbone_inv_conf"]
    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    for ax, metric in zip(axes, ("auroc", "auprc")):
        x = np.arange(len(domains))
        bw = 0.8 / len(sigs)
        for si, sname in enumerate(sigs):
            vals = []
            for d in domains:
                v = ALL[d]["view_level"]["overconfident_hallucination_gross"][sname][metric]
                vals.append(np.nan if v is None else v)
            ax.bar(x + (si - len(sigs) / 2 + 0.5) * bw, vals, bw, label=sname.replace("_", " "))
        ax.set_xticks(x)
        ax.set_xticklabels([d.replace("_", "\n") for d in domains], fontsize=13)
        ax.set_ylabel(metric.upper())
        ax.set_title(f"View-level overconfident hallucination: {metric.upper()}")
        ax.grid(axis="y", alpha=0.3)
        if metric == "auroc":
            ax.axhline(0.5, color="k", ls="--", lw=1.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    plt.tight_layout()
    save_fig(fig, f"{OUT_DIR}/fig_job9_view_hallucination_auc")

    # Fig 3: |cos theta| distributions
    fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
    bins = np.linspace(0, 1, 26)
    for d in domains:
        C = CURVES[d]
        axes[0].hist(C["cos"], bins=bins, density=True, histtype="step", lw=3, label=d.replace("_", " "))
        if C["gross"].any():
            axes[1].hist(C["cos"][C["gross"]], bins=bins, density=True, histtype="step", lw=3, label=d.replace("_", " "))
    axes[0].axvline(np.sqrt(1 / 3), color="k", ls=":", lw=2)
    axes[1].axvline(np.sqrt(1 / 3), color="k", ls=":", lw=2)
    axes[0].set_title("All pixels")
    axes[1].set_title("Gross-error pixels")
    for ax in axes:
        ax.set_xlabel("|cos theta| (principal axis vs viewing ray)")
        ax.set_ylabel("Density")
        ax.grid(alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=13)
    fig.suptitle("Anisotropic ray alignment of the strict 50%-core covariance")
    plt.tight_layout()
    save_fig(fig, f"{OUT_DIR}/fig_job9_ray_alignment")


def record(domain, res):
    ALL[domain] = res
    flush()
    pd = res["pixel_error_detection"]["fused_aniso_mcd_error"]["gross"]
    vh = res["view_level"]["overconfident_hallucination_gross"]
    ra = res["ray_alignment"]
    print(f"  [{domain}] pixel gross AUROC: s={pd['ours_cluster_dispersion_s']['auroc']}, vol={pd['ours_aniso_volume']['auroc']}, "
          f"comb={pd['ours_combined_risk']['auroc']}, invconf={pd['raw_backbone_inv_conf_mean']['auroc']} | "
          f"view halluc AUROC ours={vh['ours_overconf_attr_aniso_gate']['auroc']} | cos mean={ra['cos_theta_mean']:.3f}", flush=True)


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job9] Interpretability v2 on {dev}", flush=True)
    model = AsymmetricMASt3R.from_pretrained(
        f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth").to(dev).eval()

    tum_specs = [
        ("tum_dynamic_walking_xyz", "rgbd_dataset_freiburg3_walking_xyz", (535.4, 539.2, 320.1, 247.6), 20),
        ("tum_lowtex_nostruct_far", "rgbd_dataset_freiburg3_nostructure_notexture_far", (535.4, 539.2, 320.1, 247.6), 15),
    ]
    for dname, seq, intr, step in tum_specs:
        try:
            seq_dir = f"{DATA_ROOT}/tum/{seq}"
            rgb_l = J5.read_tum_list(f"{seq_dir}/rgb.txt")
            dep_l = J5.read_tum_list(f"{seq_dir}/depth.txt")
            dep_ts = np.array([t for t, _ in dep_l])
            pairs_rd = []
            for t, rv in rgb_l:
                j = int(np.argmin(np.abs(dep_ts - t)))
                if abs(dep_ts[j] - t) <= 0.025:
                    pairs_rd.append((rv[0], dep_l[j][1][0]))
            sel = pairs_rd[::step][:16]
            imgpaths = [f"{seq_dir}/{r}" for r, _ in sel]
            gt_d = np.array(Image.open(f"{seq_dir}/{sel[0][1]}")).astype(np.float64) / 5000.0
            pts, cfs = J5.run_mast3r_ref_view(model, imgpaths, dev, ref_idx=0)
            Hs, Ws = pts.shape[1:3]
            dm_r = cv2.resize(gt_d, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
            v = (dm_r > 0.1) & (dm_r < 8.0) & (pts[0, ..., 2] > 0.05)
            scale = float(np.median(dm_r[v] / pts[0, ..., 2][v]))
            record(dname, analyze(dname, pts * scale, cfs, gt_d, intr, "m", 0.25, 0.50, dev))
        except Exception as ex:
            print(f"  [ERROR] {dname}: {ex}", flush=True)
            traceback.print_exc()

    for sc in ("chess", "stairs"):
        dname = f"7scenes_wb_{sc}_s20"
        try:
            seq_dir = f"{DATA_ROOT}/7scenes/{sc}/seq-01"
            frames = [i * 20 for i in range(16)]
            imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames if os.path.exists(f"{seq_dir}/frame-{fi:06d}.color.png")]
            gt_d = np.array(Image.open(f"{seq_dir}/frame-{frames[0]:06d}.depth.png")).astype(np.float64)
            gt_d[(gt_d <= 0) | (gt_d == 65535)] = 0.0
            gt_d = gt_d / 1000.0
            pts, cfs = J5.run_mast3r_ref_view(model, imgpaths, dev, ref_idx=0)
            Hs, Ws = pts.shape[1:3]
            dm_r = cv2.resize(gt_d, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
            v = (dm_r > 0.1) & (dm_r < 8.0) & (pts[0, ..., 2] > 0.05)
            scale = float(np.median(dm_r[v] / pts[0, ..., 2][v]))
            record(dname, analyze(dname, pts * scale, cfs, gt_d, (585.0, 585.0, 320.0, 240.0), "m", 0.25, 0.50, dev))
        except Exception as ex:
            print(f"  [ERROR] {dname}: {ex}", flush=True)
            traceback.print_exc()

    dname = "endonerf_cutting_tissues"
    try:
        d = f"{DATA_ROOT}/endonerf/cutting_tissues_twice"
        pb = np.load(f"{d}/poses_bounds.npy")
        hwf = pb[0, :15].reshape(3, 5)[:, 4]
        F0 = float(hwf[2])
        imgs = sorted(glob.glob(f"{d}/images/*.png"))
        deps = sorted(glob.glob(f"{d}/depth/*.png"))
        idxs = np.linspace(0, len(imgs) - 1, 16, dtype=int)
        imgpaths = [imgs[i] for i in idxs]
        gt_d = np.array(Image.open(deps[idxs[0]])).astype(np.float64)
        pts, cfs = J5.run_mast3r_ref_view(model, imgpaths, dev, ref_idx=0)
        Hs, Ws = pts.shape[1:3]
        dm_r = cv2.resize(gt_d, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
        v = (dm_r > 5.0) & (pts[0, ..., 2] > 1e-3)
        scale = float(np.median(dm_r[v] / pts[0, ..., 2][v]))
        record(dname, analyze(dname, pts * scale, cfs, gt_d, (F0, F0, 320.0, 256.0), "mm", 5.0, 10.0, dev))
    except Exception as ex:
        print(f"  [ERROR] {dname}: {ex}", flush=True)
        traceback.print_exc()

    try:
        make_figures()
    except Exception as ex:
        print(f"  [ERROR figures] {ex}", flush=True)
        traceback.print_exc()
    ALL["_runtime_s"] = time.time() - t0
    flush()
    print(f"\n[Job9] DONE in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
