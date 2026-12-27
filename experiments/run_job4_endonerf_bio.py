import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 4: Novel Biological / Biomedical Real-World Application — Surgical 3D Endoscopic Tissue Reconstruction
on EndoNeRF (cutting_tissues_twice & pulling_soft_tissues) using MASt3R, DUSt3R, and VGGT-1B.
1. Evaluates 3D anatomical soft-tissue reconstruction accuracy in mm (overall, tissue-only, tool-boundary, wet specular).
2. Tests whether our estimator's gate suppression score (1 - g(r_i/s)) acts as an unsupervised, training-free detector
   of surgical instruments, wet specular artifacts, and tissue-deformation outliers (AUROC / AUPRC vs gt_masks & high error).
"""
import os
import sys
import glob
import time
import traceback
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
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

from hltgeo.exp_common import (
    METHOD_NAMES,
    run_all_methods_batched,
    batched_ft_diagnostics,
    compute_metrics,
    paired_significance,
    confidence_calibration,
    save_json,
    save_summary_csv,
)

OUT_DIR = f"{RESULTS_ROOT}/job4_endonerf_bio"
os.makedirs(OUT_DIR, exist_ok=True)

CLIPS = ["cutting_tissues_twice", "pulling_soft_tissues"]
NFR = 16


def load_endonerf_clip(clip, nfr=NFR):
    d = f"{DATA_ROOT}/endonerf/{clip}"
    pb = np.load(f"{d}/poses_bounds.npy")
    hwf = pb[0, :15].reshape(3, 5)[:, 4]
    H0, W0, F0 = int(round(hwf[0])), int(round(hwf[1])), float(hwf[2])
    CX0, CY0 = W0 / 2.0, H0 / 2.0

    imgs = sorted(glob.glob(f"{d}/images/*.png"))
    deps = sorted(glob.glob(f"{d}/depth/*.png"))
    gms = sorted(glob.glob(f"{d}/gt_masks/*.png"))
    n_tot = min(len(imgs), len(deps), len(gms))
    idxs = np.linspace(0, n_tot - 1, min(nfr, n_tot), dtype=int)
    sel_imgs = [imgs[i] for i in idxs]
    # Depth is in mm (uint8 0..255 -> 0..105mm)
    sel_deps = [np.array(Image.open(deps[i])).astype(np.float64) for i in idxs]
    sel_gms = [np.array(Image.open(gms[i])) > 127 for i in idxs]
    sel_rgb = [np.array(Image.open(imgs[i])) for i in idxs]
    return sel_imgs, sel_deps, sel_gms, sel_rgb, (H0, W0, F0, CX0, CY0)


def detect_specular_mask(rgb):
    """Identify wet endoscopic specular highlights (bright, low-saturation pixels)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[:, :, 2] >= 225) & (hsv[:, :, 1] <= 55)


def safe_auc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=np.float64)
    valid = np.isfinite(y_score)
    y_true, y_score = y_true[valid], y_score[valid]
    if len(np.unique(y_true)) < 2:
        return {"auroc": None, "auprc": None, "pos_rate": float(np.mean(y_true)) if len(y_true) else 0.0}
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
        "pos_rate": float(np.mean(y_true)),
    }


def save_bio_figure(rgb, gt_tool, spec_mask, raw_conf_map, supp_map, miscal_map, err_map_mm, out_path, title):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=180)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Endoscopic RGB Frame")
    axes[0, 1].imshow(rgb)
    overlay = np.zeros((*gt_tool.shape, 4), dtype=np.float32)
    overlay[gt_tool] = [1.0, 0.1, 0.1, 0.55]
    overlay[spec_mask & ~gt_tool] = [0.1, 0.85, 1.0, 0.55]
    axes[0, 1].imshow(overlay)
    axes[0, 1].set_title("GT Surgical Tool (Red) & Specular (Cyan)")
    im2 = axes[0, 2].imshow(np.log1p(raw_conf_map), cmap="viridis")
    axes[0, 2].set_title("Backbone Log-Confidence")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    im3 = axes[1, 0].imshow(supp_map, cmap="magma", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title("Our Gate Suppression (1 - g) [Unsupervised]")
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    im4 = axes[1, 1].imshow(np.clip(miscal_map, 0, np.percentile(miscal_map, 98) + 1e-6), cmap="inferno")
    axes[1, 1].set_title("Overconfidence Attribution w_rel*(1 - g)")
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    im5 = axes[1, 2].imshow(np.clip(err_map_mm, 0, 20.0), cmap="turbo")
    axes[1, 2].set_title("3D Reconstruction Error (mm)")
    plt.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job4] EndoNeRF Surgical 3D Reconstruction & Unsupervised Biomarker/Tool Detection on {dev}", flush=True)

    all_results = {}
    csv_rows = []

    for bb_name in ("mast3r", "dust3r", "vggt"):
        print(f"\n[Job4] Loading backbone: {bb_name} ...", flush=True)
        if bb_name == "mast3r":
            model = AsymmetricMASt3R.from_pretrained(
                f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
            ).to(dev).eval()
        elif bb_name == "dust3r":
            model = AsymmetricCroCo3DStereo.from_pretrained(
                "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"
            ).to(dev).eval()
        else:
            model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()

        all_results[bb_name] = {}

        for clip in CLIPS:
            t0 = time.time()
            try:
                imgpaths, gt_deps, gt_gms, rgbs, (H0, W0, F0, CX0, CY0) = load_endonerf_clip(clip, nfr=NFR)
                # Build dense multi-frame 3D pointmap stack in camera frame (stationary stereo endoscope)
                # Shape: pts_frames [S, Hs, Ws, 3], conf_frames [S, Hs, Ws]
                if bb_name in ("mast3r", "dust3r"):
                    images = load_images(imgpaths, size=512, verbose=False)
                    # Anchor all frames to reference frame 0 + complete pairs for multi-view redundancy
                    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                    out = inference(pairs, model, dev, batch_size=8, verbose=False)
                    v1, p1 = out["view1"], out["pred1"]
                    def get(d, k, idx):
                        x = d[k][idx]
                        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
                    nP = len(p1["pts3d"]) if isinstance(p1["pts3d"], (list, tuple)) else p1["pts3d"].shape[0]
                    # Collect all predictions for reference view 0 AND all frames (for temporal tissue fusion)
                    by_view = {i: [] for i in range(len(imgpaths))}
                    for idx in range(nP):
                        a = int(get(v1, "idx", idx))
                        by_view[a].append((get(p1, "pts3d", idx), get(p1, "conf", idx)))
                    # Build per-frame median pointmap (representing each frame t in camera frame), then fuse across S frames
                    # Wait: for stationary endoscope, each pixel (y,x) sees tissue across all frames EXCEPT when occluded by moving tool!
                    # Fusing across the S temporal frames at each pixel (y,x) directly fuses tissue while rejecting moving surgical instruments!
                    pts_list, conf_list = [], []
                    for a in range(len(imgpaths)):
                        if not by_view[a]:
                            continue
                        # Use pair (a, (a+1)%S) for single-frame prediction at time t=a
                        pts_list.append(by_view[a][0][0])
                        conf_list.append(by_view[a][0][1])
                    pts_stack = np.stack(pts_list, axis=0)    # [S, Hs, Ws, 3]
                    conf_stack = np.stack(conf_list, axis=0)  # [S, Hs, Ws]
                else:
                    images = load_and_preprocess_images(imgpaths).to(dev)
                    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=dtype):
                            pred = model(images)
                    dep = pred["depth"].detach().float().cpu().numpy()
                    dcf = pred["depth_conf"].detach().float().cpu().numpy()
                    if dep.ndim == 5:
                        dep, dcf = dep[0], dcf[0]
                    if dep.shape[-1] == 1:
                        dep = dep[..., 0]
                    S, Hs, Ws = dep.shape
                    fx, fy = F0 * (Ws / float(W0)), F0 * (Hs / float(H0))
                    cx, cy = CX0 * (Ws / float(W0)), CY0 * (Hs / float(H0))
                    yy, xx = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing="ij")
                    pts_stack = np.zeros((S, Hs, Ws, 3), dtype=np.float32)
                    for s in range(S):
                        z = dep[s]
                        pts_stack[s, :, :, 0] = (xx - cx) / fx * z
                        pts_stack[s, :, :, 1] = (yy - cy) / fy * z
                        pts_stack[s, :, :, 2] = z
                    conf_stack = np.maximum(dcf, 1e-6)

                S, Hs, Ws, _ = pts_stack.shape
                # Resize GT depth (mm), tool masks, and RGB to (Hs, Ws)
                gt_deps_r = np.stack([cv2.resize(d, (Ws, Hs), interpolation=cv2.INTER_NEAREST) for d in gt_deps], axis=0)
                gt_gms_r = np.stack([cv2.resize(g.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0 for g in gt_gms], axis=0)
                spec_r = np.stack([detect_specular_mask(cv2.resize(r, (Ws, Hs), interpolation=cv2.INTER_AREA)) for r in rgbs], axis=0)

                # Calibrate global metric scale (mm) using median ratio on valid tissue pixels
                valid_tissue = (gt_deps_r > 5.0) & (~gt_gms_r) & (pts_stack[..., 2] > 1e-3)
                scale_mm = float(np.median(gt_deps_r[valid_tissue] / pts_stack[..., 2][valid_tissue]))
                pts_mm = pts_stack * scale_mm

                # Compute GT 3D tissue surface (median of valid non-tool GT 3D points across clip)
                fx, fy = F0 * (Ws / float(W0)), F0 * (Hs / float(H0))
                cx, cy = CX0 * (Ws / float(W0)), CY0 * (Hs / float(H0))
                yy, xx = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing="ij")
                gt_pts_all = np.zeros((S, Hs, Ws, 3), dtype=np.float64)
                for s in range(S):
                    z = gt_deps_r[s]
                    gt_pts_all[s, :, :, 0] = (xx - cx) / fx * z
                    gt_pts_all[s, :, :, 1] = (yy - cy) / fy * z
                    gt_pts_all[s, :, :, 2] = z

                # Reference anatomical tissue 3D point per pixel (from non-tool valid GT depth frames)
                valid_gt_tissue = (gt_deps_r > 5.0) & (~gt_gms_r)
                has_tissue_gt = valid_gt_tissue.sum(axis=0) >= 3  # [Hs, Ws]
                gt_tissue_3d = np.zeros((Hs, Ws, 3), dtype=np.float64)
                for c_dim in range(3):
                    vals = np.where(valid_gt_tissue, gt_pts_all[..., c_dim], np.nan)
                    gt_tissue_3d[..., c_dim] = np.nanmedian(vals, axis=0)

                # Flatten valid pixels [M, S, 3] for dense aggregation across S frames
                py_v, px_v = np.where(has_tissue_gt)
                X_all = pts_mm[:, py_v, px_v, :].transpose(1, 0, 2)      # [M, S, 3]
                w_all = np.maximum(conf_stack[:, py_v, px_v].T, 1e-6)    # [M, S]
                gt_all = gt_tissue_3d[py_v, px_v]                        # [M, 3]
                tool_any = gt_gms_r[:, py_v, px_v].any(axis=0)           # pixel occluded by tool in >=1 frame
                tool_frac = gt_gms_r[:, py_v, px_v].mean(axis=0)
                spec_any = spec_r[:, py_v, px_v].any(axis=0)
                mask_all = np.ones(w_all.shape, dtype=bool)

                # Run ALL 13 aggregators (in mm!)
                preds = run_all_methods_batched(X_all, w_all, mask_all, device=dev, chunk=4096)
                clip_res = {
                    "n_pixels": int(len(X_all)),
                    "n_frames": int(S),
                    "scale_mm": float(scale_mm),
                    "regions": {},
                }
                region_masks = {
                    "overall": np.ones(len(X_all), dtype=bool),
                    "tissue_clean": ~tool_any,
                    "tool_occluded_region": tool_any,
                    "heavy_tool_region_ge25pct": tool_frac >= 0.25,
                    "wet_specular_region": spec_any,
                }
                errs_by_m = {m: np.linalg.norm(preds[m] - gt_all, axis=1) for m in METHOD_NAMES}
                for rname, rmask in region_masks.items():
                    if rmask.sum() < 20:
                        continue
                    clip_res["regions"][rname] = {}
                    for m in METHOD_NAMES:
                        met = compute_metrics(errs_by_m[m][rmask], thr1=5.0, thr2=10.0)
                        clip_res["regions"][rname][m] = met
                        csv_rows.append({
                            "backbone": bb_name, "clip": clip, "region": rname, "method": m, **met,
                        })
                    clip_res["regions"][rname]["_significance_"] = {
                        ours: {
                            base: paired_significance(errs_by_m[ours][rmask], errs_by_m[base][rmask])
                            for base in ("coord_median", "conf_mean", "wgm", "gwgm_orig")
                        }
                        for ours in ("ft_mean", "tc_gwgm", "aniso_ft_mean", "core_ft_mean")
                    }

                # ---------------------------------------------------------------
                # Unsupervised Surgical Tool, Specular, & Gross-Error Detection!
                # ---------------------------------------------------------------
                with torch.no_grad():
                    Xt = torch.as_tensor(X_all, dtype=torch.float32, device=dev)
                    wt = torch.as_tensor(w_all, dtype=torch.float32, device=dev)
                    diag = batched_ft_diagnostics(Xt, wt)
                    supp = diag["suppression"].cpu().numpy()       # [M, S]
                    miscal = diag["miscal_attr"].cpu().numpy()     # [M, S]
                    u_score = diag["u"].cpu().numpy()              # [M, S]
                    cm_med = np.median(X_all, axis=1, keepdims=True)
                    cm_res = np.linalg.norm(X_all - cm_med, axis=2)  # [M, S]

                # Per-(pixel, frame) labels
                y_tool = gt_gms_r[:, py_v, px_v].T.ravel()        # [M*S]
                y_spec = spec_r[:, py_v, px_v].T.ravel()          # [M*S]
                per_err = np.linalg.norm(X_all - gt_all[:, None, :], axis=2).ravel()
                y_err5 = per_err > 5.0
                y_err10 = per_err > 10.0
                inv_conf = (1.0 / np.maximum(w_all, 1e-6)).ravel()
                # Also overconfident error: top-30% conf AND err > 5mm
                y_overconf_err = (w_all.ravel() >= np.percentile(w_all, 70)) & (per_err > 5.0)

                clip_res["unsupervised_detection"] = {
                    "surgical_tool_mask": {
                        "our_gate_suppression": safe_auc(y_tool, supp.ravel()),
                        "our_normalized_residual_u": safe_auc(y_tool, u_score.ravel()),
                        "our_overconf_attribution": safe_auc(y_tool, miscal.ravel()),
                        "coord_median_residual": safe_auc(y_tool, cm_res.ravel()),
                        "raw_backbone_inv_conf": safe_auc(y_tool, inv_conf),
                    },
                    "wet_specular_artifact": {
                        "our_gate_suppression": safe_auc(y_spec, supp.ravel()),
                        "our_normalized_residual_u": safe_auc(y_spec, u_score.ravel()),
                        "coord_median_residual": safe_auc(y_spec, cm_res.ravel()),
                        "raw_backbone_inv_conf": safe_auc(y_spec, inv_conf),
                    },
                    "gross_error_gt_5mm": {
                        "our_gate_suppression": safe_auc(y_err5, supp.ravel()),
                        "our_normalized_residual_u": safe_auc(y_err5, u_score.ravel()),
                        "coord_median_residual": safe_auc(y_err5, cm_res.ravel()),
                        "raw_backbone_inv_conf": safe_auc(y_err5, inv_conf),
                    },
                    "gross_error_gt_10mm": {
                        "our_gate_suppression": safe_auc(y_err10, supp.ravel()),
                        "our_normalized_residual_u": safe_auc(y_err10, u_score.ravel()),
                        "coord_median_residual": safe_auc(y_err10, cm_res.ravel()),
                        "raw_backbone_inv_conf": safe_auc(y_err10, inv_conf),
                    },
                    "overconfident_hallucination_gt5mm": {
                        "our_overconf_attribution": safe_auc(y_overconf_err, miscal.ravel()),
                        "our_gate_suppression": safe_auc(y_overconf_err, supp.ravel()),
                        "coord_median_residual": safe_auc(y_overconf_err, cm_res.ravel()),
                        "raw_backbone_inv_conf": safe_auc(y_overconf_err, inv_conf),
                    },
                }

                # Save publication-ready visualization for middle frame (frame S//2)
                if bb_name in ("mast3r", "vggt"):
                    f_idx = S // 2
                    supp_img = np.zeros((Hs, Ws), dtype=np.float32)
                    miscal_img = np.zeros((Hs, Ws), dtype=np.float32)
                    err_img = np.zeros((Hs, Ws), dtype=np.float32)
                    supp_img[py_v, px_v] = supp[:, f_idx]
                    miscal_img[py_v, px_v] = miscal[:, f_idx]
                    err_img[py_v, px_v] = np.linalg.norm(X_all[:, f_idx, :] - gt_all, axis=1)
                    rgb_r = cv2.resize(rgbs[f_idx], (Ws, Hs), interpolation=cv2.INTER_AREA)
                    save_bio_figure(
                        rgb_r, gt_gms_r[f_idx], spec_r[f_idx], conf_stack[f_idx],
                        supp_img, miscal_img, err_img,
                        f"{OUT_DIR}/fig_endonerf_{bb_name}_{clip}.png",
                        f"EndoNeRF ({clip}) [{bb_name.upper()}]: Unsupervised Surgical Tool & Tissue Outlier Attribution",
                    )

                all_results[bb_name][clip] = clip_res
                t_ov = clip_res["regions"]["overall"]
                t_tl = clip_res["regions"].get("tool_occluded_region", t_ov)
                auroc_tool = clip_res["unsupervised_detection"]["surgical_tool_mask"]["our_normalized_residual_u"]["auroc"]
                auroc_conf = clip_res["unsupervised_detection"]["surgical_tool_mask"]["raw_backbone_inv_conf"]["auroc"]
                print(
                    f"  [{bb_name:6s} {clip:22s}] ({time.time()-t0:.1f}s) | "
                    f"Tool-Region Med(mm): mean={t_tl['conf_mean']['median']:.2f} "
                    f"cm={t_tl['coord_median']['median']:.2f} "
                    f"ftm={t_tl['ft_mean']['median']:.2f} | "
                    f"Tool AUROC: ours={auroc_tool:.3f} vs inv_conf={auroc_conf:.3f}",
                    flush=True,
                )
            except Exception as ex:
                print(f"  [ERROR] {bb_name} {clip}: {ex}", flush=True)
                traceback.print_exc()

            save_json(f"{OUT_DIR}/results_endonerf_bio.json", all_results)
            save_summary_csv(f"{OUT_DIR}/summary_endonerf_bio.csv", csv_rows)

        del model
        torch.cuda.empty_cache()

    print(f"\n[Job4] DONE in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
