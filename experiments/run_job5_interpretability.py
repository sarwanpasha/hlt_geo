import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 5: Novel Interpretability & Diagnostics Suite.
Across 4 diverse domains:
  1. TUM Dynamic (rgbd_dataset_freiburg3_walking_xyz)
  2. TUM Low-Texture (rgbd_dataset_freiburg3_nostructure_notexture_far)
  3. 7-Scenes Wide-Baseline (chess & stairs, stride=20)
  4. Biomedical Surgical Endoscopy (EndoNeRF cutting_tissues_twice)
Computes per-pixel:
  - Gate Suppression Maps: S_i = 1 - g(r_i / s)
  - Confidence Miscalibration Attribution Maps: M_i = (w_i / med(w)) * (1 - g_i)
  - Scale-Inflation Early Warning: s / s_in
Quantifies AUROC / AUPRC for detecting:
  - Gross 3D errors (>0.25m, >0.50m; or >5mm for EndoNeRF)
  - Overconfident neural hallucinations (top-25% confidence AND gross error!)
compared against raw backbone uncertainty (1 / conf) and coordinate-median residual!
Saves high-resolution PNG + PDF overlays and full JSON/CSV results.
"""
import os
import sys
import glob
import time
import traceback
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = HLTGEO_ROOT

add_external_paths()

import mast3r.utils.path_to_dust3r  # noqa
from mast3r.model import AsymmetricMASt3R
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs

from hltgeo.exp_common import (
    batched_ft_diagnostics,
    confidence_calibration,
    save_json,
    save_summary_csv,
)

OUT_DIR = f"{RESULTS_ROOT}/interpretability"
os.makedirs(OUT_DIR, exist_ok=True)

W0, H0 = 640, 480


def safe_auc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=np.float64)
    v = np.isfinite(y_score)
    y_true, y_score = y_true[v], y_score[v]
    if len(np.unique(y_true)) < 2:
        return {"auroc": None, "auprc": None, "pos_rate": float(np.mean(y_true)) if len(y_true) else 0.0}
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
        "pos_rate": float(np.mean(y_true)),
    }


def read_tum_list(fn):
    L = []
    with open(fn) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            p = ln.split()
            L.append((float(p[0]), p[1:]))
    return L


def quat_to_T(vals):
    tx, ty, tz, qx, qy, qz, qw = [float(x) for x in vals]
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) + 1e-12
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    R = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    return T


def save_interp_figure(rgb, err_map, conf_map, supp_map, miscal_map, scale_map, out_stem, title, err_cap=0.5, unit="m"):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=200)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Input RGB View")

    im1 = axes[0, 1].imshow(np.clip(err_map, 0, err_cap), cmap="turbo")
    axes[0, 1].set_title(f"True 3D Error ({unit})")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    im2 = axes[0, 2].imshow(np.log1p(np.maximum(conf_map, 0)), cmap="viridis")
    axes[0, 2].set_title("Backbone Log-Confidence")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    im3 = axes[1, 0].imshow(np.clip(supp_map, 0, 1), cmap="magma", vmin=0, vmax=1)
    axes[1, 0].set_title("Gate Suppression Map (1 - g)")
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    vmax_m = float(np.percentile(miscal_map[np.isfinite(miscal_map)], 98) + 1e-6)
    im4 = axes[1, 1].imshow(np.clip(miscal_map, 0, vmax_m), cmap="inferno")
    axes[1, 1].set_title("Overconfidence Attribution w_rel*(1 - g)")
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    vmax_s = float(np.percentile(scale_map[np.isfinite(scale_map)], 98) + 1e-6)
    im5 = axes[1, 2].imshow(np.clip(scale_map, 0, vmax_s), cmap="plasma")
    axes[1, 2].set_title(f"Scale-Inflation Early Warning s ({unit})")
    plt.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{out_stem}.png", bbox_inches="tight")
    plt.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def analyze_dense_view(pts_stack, conf_stack, gt_depth, rgb_orig, intr, gross_thr, severe_thr, dev, out_stem, title, unit="m"):
    """Dense per-pixel interpretability analysis for a reference view (all pixels Hs x Ws)."""
    K, Hs, Ws, _ = pts_stack.shape
    FX, FY, CX, CY = intr
    # Resize GT depth & RGB to (Hs, Ws)
    dm = cv2.resize(gt_depth, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
    rgb = cv2.resize(rgb_orig, (Ws, Hs), interpolation=cv2.INTER_AREA)
    fx, fy = FX * (Ws / float(W0)), FY * (Hs / float(H0))
    cx, cy = CX * (Ws / float(W0)), CY * (Hs / float(H0))
    yy, xx = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing="ij")
    valid = (dm > (5.0 if unit == "mm" else 0.05)) & (dm < (250.0 if unit == "mm" else 8.0))
    gt_pts = np.stack([(xx - cx) / fx * dm, (yy - cy) / fy * dm, dm], axis=-1)

    py_v, px_v = np.where(valid)
    X_all = pts_stack[:, py_v, px_v, :].transpose(1, 0, 2)  # [M, K, 3]
    w_all = np.maximum(conf_stack[:, py_v, px_v].T, 1e-6)   # [M, K]
    gt_all = gt_pts[py_v, px_v]                             # [M, 3]

    # Run batched_ft_diagnostics in chunks on GPU
    M = len(X_all)
    supp = np.zeros((M, K), dtype=np.float32)
    miscal = np.zeros((M, K), dtype=np.float32)
    u_val = np.zeros((M, K), dtype=np.float32)
    scale_s = np.zeros(M, dtype=np.float32)
    with torch.no_grad():
        for st in range(0, M, 8192):
            en = min(M, st + 8192)
            Xt = torch.as_tensor(X_all[st:en], dtype=torch.float32, device=dev)
            wt = torch.as_tensor(w_all[st:en], dtype=torch.float32, device=dev)
            d = batched_ft_diagnostics(Xt, wt)
            supp[st:en] = d["suppression"].cpu().numpy()
            miscal[st:en] = d["miscal_attr"].cpu().numpy()
            u_val[st:en] = d["u"].cpu().numpy()
            scale_s[st:en] = d["scale_s"].cpu().numpy()

    cm_med = np.median(X_all, axis=1, keepdims=True)
    cm_res = np.linalg.norm(X_all - cm_med, axis=2)  # [M, K]
    per_err = np.linalg.norm(X_all - gt_all[:, None, :], axis=2)  # [M, K]
    inv_conf = 1.0 / np.maximum(w_all, 1e-6)

    # Labels
    y_gross = (per_err > gross_thr).ravel()
    y_severe = (per_err > severe_thr).ravel()
    c_top25 = w_all >= np.percentile(w_all, 75)
    y_overconf_gross = (c_top25 & (per_err > gross_thr)).ravel()
    y_overconf_severe = (c_top25 & (per_err > severe_thr)).ravel()

    # Scale-inflation early warning at pixel level: does high scale_s predict high mean/max error at that pixel?
    pix_max_err = per_err.max(axis=1)
    y_pix_has_gross = pix_max_err > gross_thr
    s_in = float(np.median(scale_s)) + 1e-9
    scale_ratio = scale_s / s_in

    metrics = {
        "n_valid_pixels": int(M),
        "n_views": int(K),
        "unit": unit,
        "gross_thr": gross_thr,
        "severe_thr": severe_thr,
        "s_in_median": s_in,
        "calibration": confidence_calibration(w_all.ravel(), per_err.ravel(), thr1=gross_thr, thr2=severe_thr),
        "gross_error_detection": {
            "our_gate_suppression": safe_auc(y_gross, supp.ravel()),
            "our_normalized_residual_u": safe_auc(y_gross, u_val.ravel()),
            "coord_median_residual": safe_auc(y_gross, cm_res.ravel()),
            "raw_backbone_inv_conf": safe_auc(y_gross, inv_conf.ravel()),
        },
        "severe_error_detection": {
            "our_gate_suppression": safe_auc(y_severe, supp.ravel()),
            "our_normalized_residual_u": safe_auc(y_severe, u_val.ravel()),
            "coord_median_residual": safe_auc(y_severe, cm_res.ravel()),
            "raw_backbone_inv_conf": safe_auc(y_severe, inv_conf.ravel()),
        },
        "overconfident_hallucination_gross": {
            "our_overconf_attribution": safe_auc(y_overconf_gross, miscal.ravel()),
            "our_gate_suppression": safe_auc(y_overconf_gross, supp.ravel()),
            "our_normalized_residual_u": safe_auc(y_overconf_gross, u_val.ravel()),
            "coord_median_residual": safe_auc(y_overconf_gross, cm_res.ravel()),
            "raw_backbone_inv_conf": safe_auc(y_overconf_gross, inv_conf.ravel()),
        },
        "overconfident_hallucination_severe": {
            "our_overconf_attribution": safe_auc(y_overconf_severe, miscal.ravel()),
            "our_gate_suppression": safe_auc(y_overconf_severe, supp.ravel()),
            "coord_median_residual": safe_auc(y_overconf_severe, cm_res.ravel()),
            "raw_backbone_inv_conf": safe_auc(y_overconf_severe, inv_conf.ravel()),
        },
        "scale_inflation_early_warning": {
            "scale_ratio_vs_pixel_gross": safe_auc(y_pix_has_gross, scale_ratio),
            "mean_conf_inv_vs_pixel_gross": safe_auc(y_pix_has_gross, 1.0 / np.mean(w_all, axis=1)),
        },
    }

    # Build 2D dense maps (averaged over K views for clean visual overlay)
    err_map = np.zeros((Hs, Ws), dtype=np.float32)
    conf_map = np.zeros((Hs, Ws), dtype=np.float32)
    supp_map = np.zeros((Hs, Ws), dtype=np.float32)
    miscal_map = np.zeros((Hs, Ws), dtype=np.float32)
    scale_map = np.zeros((Hs, Ws), dtype=np.float32)
    err_map[py_v, px_v] = per_err.mean(axis=1)
    conf_map[py_v, px_v] = w_all.mean(axis=1)
    supp_map[py_v, px_v] = supp.mean(axis=1)
    miscal_map[py_v, px_v] = miscal.mean(axis=1)
    scale_map[py_v, px_v] = scale_s

    save_interp_figure(
        rgb, err_map, conf_map, supp_map, miscal_map, scale_map,
        out_stem, title, err_cap=severe_thr, unit=unit,
    )
    return metrics


def run_mast3r_ref_view(model, imgpaths, dev, ref_idx=0):
    images = load_images(imgpaths, size=512, verbose=False)
    # Build star graph centered on ref_idx (fast & gives K = len(imgpaths)-1 predictions for ref_idx!)
    pairs = []
    for j in range(len(images)):
        if j == ref_idx:
            continue
        pairs.append((images[ref_idx], images[j]))
    out = inference(pairs, model, dev, batch_size=8, verbose=False)
    p1 = out["pred1"]
    pts = [p1["pts3d"][i].detach().float().cpu().numpy() for i in range(len(pairs))]
    cfs = [p1["conf"][i].detach().float().cpu().numpy() for i in range(len(pairs))]
    return np.stack(pts, axis=0), np.stack(cfs, axis=0)


def main():
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job5] Interpretability & Diagnostics Suite starting on {dev}", flush=True)
    model = AsymmetricMASt3R.from_pretrained(
        f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    ).to(dev).eval()

    results = {}
    csv_rows = []

    def record(domain, met):
        results[domain] = met
        for task_k in ("gross_error_detection", "severe_error_detection", "overconfident_hallucination_gross", "overconfident_hallucination_severe"):
            for sig_k, vals in met[task_k].items():
                csv_rows.append({"domain": domain, "task": task_k, "signal": sig_k, **vals})
        save_json(f"{OUT_DIR}/results_interpretability.json", results)
        save_summary_csv(f"{OUT_DIR}/summary_interpretability.csv", csv_rows)

    # 1. TUM Dynamic (walking_xyz) & 2. TUM Low-Texture (nostructure_notexture_far)
    tum_specs = [
        ("tum_dynamic_walking_xyz", "rgbd_dataset_freiburg3_walking_xyz", (535.4, 539.2, 320.1, 247.6), 20),
        ("tum_lowtex_nostruct_far", "rgbd_dataset_freiburg3_nostructure_notexture_far", (535.4, 539.2, 320.1, 247.6), 15),
    ]
    for dname, seq, intr, step in tum_specs:
        try:
            seq_dir = f"{DATA_ROOT}/tum/{seq}"
            rgb_l = read_tum_list(f"{seq_dir}/rgb.txt")
            dep_l = read_tum_list(f"{seq_dir}/depth.txt")
            dep_ts = np.array([t for t, _ in dep_l])
            pairs_rd = []
            for t, rv in rgb_l:
                j = int(np.argmin(np.abs(dep_ts - t)))
                if abs(dep_ts[j] - t) <= 0.025:
                    pairs_rd.append((rv[0], dep_l[j][1][0]))
            sel = pairs_rd[::step][:16]
            imgpaths = [f"{seq_dir}/{r}" for r, _ in sel]
            gt_d = np.array(Image.open(f"{seq_dir}/{sel[0][1]}")).astype(np.float64) / 5000.0
            rgb0 = np.array(Image.open(imgpaths[0]))
            pts, cfs = run_mast3r_ref_view(model, imgpaths, dev, ref_idx=0)
            # Calibrate metric scale against GT depth
            Hs, Ws = pts.shape[1:3]
            dm_r = cv2.resize(gt_d, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
            v = (dm_r > 0.1) & (dm_r < 8.0) & (pts[0, ..., 2] > 0.05)
            scale = float(np.median(dm_r[v] / pts[0, ..., 2][v]))
            met = analyze_dense_view(
                pts * scale, cfs, gt_d, rgb0, intr, 0.25, 0.50, dev,
                f"{OUT_DIR}/fig_interp_{dname}", f"Interpretability: {dname} (MASt3R)", unit="m"
            )
            record(dname, met)
            print(
                f"  [{dname}] Gross AUROC: ours_u={met['gross_error_detection']['our_normalized_residual_u']['auroc']:.3f}, "
                f"inv_conf={met['gross_error_detection']['raw_backbone_inv_conf']['auroc']:.3f} | "
                f"Overconf Halluc AUROC: ours_miscal={met['overconfident_hallucination_gross']['our_overconf_attribution']['auroc']:.3f} "
                f"vs inv_conf={met['overconfident_hallucination_gross']['raw_backbone_inv_conf']['auroc']:.3f}",
                flush=True,
            )
        except Exception as ex:
            print(f"  [ERROR] {dname}: {ex}", flush=True)
            traceback.print_exc()

    # 3. 7-Scenes Wide-Baseline (chess & stairs, stride=20)
    for sc in ("chess", "stairs"):
        dname = f"7scenes_wb_{sc}_s20"
        try:
            seq_dir = f"{DATA_ROOT}/7scenes/{sc}/seq-01"
            frames = [i * 20 for i in range(16)]
            imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames if os.path.exists(f"{seq_dir}/frame-{fi:06d}.color.png")]
            gt_d = np.array(Image.open(f"{seq_dir}/frame-{frames[0]:06d}.depth.png")).astype(np.float64)
            gt_d[(gt_d <= 0) | (gt_d == 65535)] = 0.0
            gt_d = gt_d / 1000.0
            rgb0 = np.array(Image.open(imgpaths[0]))
            pts, cfs = run_mast3r_ref_view(model, imgpaths, dev, ref_idx=0)
            Hs, Ws = pts.shape[1:3]
            dm_r = cv2.resize(gt_d, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
            v = (dm_r > 0.1) & (dm_r < 8.0) & (pts[0, ..., 2] > 0.05)
            scale = float(np.median(dm_r[v] / pts[0, ..., 2][v]))
            met = analyze_dense_view(
                pts * scale, cfs, gt_d, rgb0, (585.0, 585.0, 320.0, 240.0), 0.25, 0.50, dev,
                f"{OUT_DIR}/fig_interp_{dname}", f"Interpretability: 7-Scenes {sc} Wide-Baseline (stride=20)", unit="m"
            )
            record(dname, met)
            print(
                f"  [{dname}] Gross AUROC: ours_u={met['gross_error_detection']['our_normalized_residual_u']['auroc']:.3f}, "
                f"inv_conf={met['gross_error_detection']['raw_backbone_inv_conf']['auroc']:.3f} | "
                f"Overconf Halluc AUROC: ours_miscal={met['overconfident_hallucination_gross']['our_overconf_attribution']['auroc']:.3f}",
                flush=True,
            )
        except Exception as ex:
            print(f"  [ERROR] {dname}: {ex}", flush=True)
            traceback.print_exc()

    # 4. EndoNeRF (cutting_tissues_twice)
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
        gt_d = np.array(Image.open(deps[idxs[0]])).astype(np.float64)  # mm
        rgb0 = np.array(Image.open(imgpaths[0]))
        pts, cfs = run_mast3r_ref_view(model, imgpaths, dev, ref_idx=0)
        Hs, Ws = pts.shape[1:3]
        dm_r = cv2.resize(gt_d, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
        v = (dm_r > 5.0) & (pts[0, ..., 2] > 1e-3)
        scale = float(np.median(dm_r[v] / pts[0, ..., 2][v]))
        met = analyze_dense_view(
            pts * scale, cfs, gt_d, rgb0, (F0, F0, 320.0, 256.0), 5.0, 10.0, dev,
            f"{OUT_DIR}/fig_interp_{dname}", "Interpretability: EndoNeRF Surgical Tissue (mm)", unit="mm"
        )
        record(dname, met)
        print(
            f"  [{dname}] Gross(>5mm) AUROC: ours_u={met['gross_error_detection']['our_normalized_residual_u']['auroc']:.3f}, "
            f"inv_conf={met['gross_error_detection']['raw_backbone_inv_conf']['auroc']:.3f} | "
            f"Overconf Halluc AUROC: ours_miscal={met['overconfident_hallucination_gross']['our_overconf_attribution']['auroc']:.3f}",
            flush=True,
        )
    except Exception as ex:
        print(f"  [ERROR] {dname}: {ex}", flush=True)
        traceback.print_exc()

    print(f"\n[Job5] DONE in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
