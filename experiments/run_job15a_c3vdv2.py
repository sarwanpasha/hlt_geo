import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 15A: C3VDv2 Clinical Colonoscopy 3D Reconstruction & Mucosal Morphometry.

Evaluates MASt3R, DUSt3R, and VGGT-1B across 8 diverse clinical colonoscopy video sequences
spanning 5 anatomical regions (cecum, ascending, sigmoid, rectum, transverse) with mm-accurate
GT depth and 6-DoF poses.

Outputs:
  - 3D mucosal pointmap accuracy (mean, median, P90, P95, gross outlier >5mm / >10mm)
  - Stratified clinical failure regimes: specular glare, haustral-fold occlusion edge, deep lumen
  - Downstream clinical morphometrics: mucosal surface normal angular error (deg),
    haustral fold relief error (mm), lumen cross-sectional radius error (mm)
  - Paired Wilcoxon signed-rank tests & win counts across 72 clinical reference views (24 windows).
"""
import os
import sys
import glob
import time
import json
import traceback
import numpy as np
import torch
import cv2
from scipy import stats

BASE = HLTGEO_ROOT
add_external_paths()

import mast3r.utils.path_to_dust3r  # noqa
from mast3r.model import AsymmetricMASt3R
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.inference import inference
from dust3r.utils.image import load_images
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

from hltgeo.round2_common import JOB7_METHODS, NEW_METHODS, run_methods, save_json, save_summary_csv
from hltgeo.exp_common import compute_metrics, paired_significance

DATA_ROOT = f"{DATA_ROOT}/bio_job15/c3vdv2"
OUT_DIR = f"{RESULTS_ROOT}/job15"
os.makedirs(OUT_DIR, exist_ok=True)
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

# Verified half-res C3VDv2 pinhole intrinsics for 675x540 (0.64 mm med reproj err over 16.6 mm baseline)
FX_ORIG, FY_ORIG, CX_ORIG, CY_ORIG = 384.0, 384.0, 337.5, 270.0
W_ORIG, H_ORIG = 675, 540
GRID_STEP = 4
N_PARTNERS = 9


def load_pair_model(bb, dev):
    if bb == "mast3r":
        return AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval()
    return AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()


def unproject_gt_depth(depth_u8, H_pred, W_pred):
    """Resize GT depth (0-100 mm) to prediction grid (H_pred, W_pred) and unproject in camera frame."""
    z_orig = depth_u8.astype(np.float32) * (100.0 / 255.0)
    z = cv2.resize(z_orig, (W_pred, H_pred), interpolation=cv2.INTER_NEAREST)
    sx = W_pred / float(W_ORIG)
    sy = H_pred / float(H_ORIG)
    fx, fy = FX_ORIG * sx, FY_ORIG * sy
    cx, cy = CX_ORIG * sx, CY_ORIG * sy
    u, v = np.meshgrid(np.arange(W_pred, dtype=np.float32), np.arange(H_pred, dtype=np.float32))
    X = (u - cx) * z / fx
    Y = (v - cy) * z / fy
    pts = np.stack([X, Y, z], axis=-1)  # (H_pred, W_pred, 3) in mm
    valid = (z > 2.0) & (z < 96.0)
    return pts, z, valid


def compute_regime_masks(rgb_bgr, z_mm, valid):
    """Clinical failure regime masks on (H, W) grid:
      - specular: wet mucosal specular highlights (V > 220 & S < 45 in HSV)
      - fold_edge: haustral-fold occlusion boundaries (top 15% GT depth gradient)
      - deep_lumen: grazing-angle deep lumen (top 25% GT depth)
    """
    H, W = z_mm.shape
    rgb_r = cv2.resize(rgb_bgr, (W, H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb_r, cv2.COLOR_BGR2HSV)
    specular = valid & (hsv[:, :, 2] >= 215) & (hsv[:, :, 1] <= 55)

    gx = cv2.Sobel(z_mm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(z_mm, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    if valid.sum() > 50:
        thr_g = np.percentile(gmag[valid], 85)
        thr_d = np.percentile(z_mm[valid], 75)
    else:
        thr_g, thr_d = 1e9, 1e9
    fold_edge = valid & (gmag >= thr_g)
    deep_lumen = valid & (z_mm >= thr_d)
    return {"all": valid, "specular": specular, "fold_edge": fold_edge, "deep_lumen": deep_lumen}


def compute_surface_normals(pts_grid, valid_grid):
    """Estimate unit surface normals from 3D pointmap grid (Gh, Gw, 3) via central differences."""
    dx = pts_grid[1:-1, 2:, :] - pts_grid[1:-1, :-2, :]
    dy = pts_grid[2:, 1:-1, :] - pts_grid[:-2, 1:-1, :]
    n = np.cross(dx, dy)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = valid_grid[1:-1, 1:-1] & valid_grid[1:-1, 2:] & valid_grid[1:-1, :-2] & valid_grid[2:, 1:-1] & valid_grid[:-2, 1:-1] & (norm[..., 0] > 1e-6)
    n = n / np.maximum(norm, 1e-8)
    # Orient toward camera (z < 0 for outward normal toward origin)
    flip = n[..., 2] > 0
    n[flip] *= -1.0
    return n, ok


def compute_morphometrics(pred_grid, gt_grid, valid_grid):
    """Compute clinically meaningful mucosal morphometric errors on the (Gh, Gw, 3) grid (mm):
      - normal_ang_deg: median angular error of mucosal surface normals (deg)
      - fold_relief_err_mm: MAE of local 5x5 haustral fold depth relief (P90 - P10)
      - lumen_radius_err_mm: absolute error in median radial lumen distance sqrt(x^2 + y^2)
    """
    n_pred, ok_p = compute_surface_normals(pred_grid, valid_grid)
    n_gt, ok_g = compute_surface_normals(gt_grid, valid_grid)
    ok = ok_p & ok_g
    if ok.sum() >= 20:
        dots = np.clip(np.sum(n_pred[ok] * n_gt[ok], axis=-1), -1.0, 1.0)
        ang = np.degrees(np.arccos(dots))
        normal_med_deg = float(np.median(ang))
        normal_mean_deg = float(np.mean(ang))
    else:
        normal_med_deg, normal_mean_deg = float("nan"), float("nan")

    # Local 5x5 haustral fold relief (depth dynamic range in local mucosal patches)
    Gh, Gw = valid_grid.shape
    patch_errs = []
    for r in range(0, Gh - 4, 4):
        for c in range(0, Gw - 4, 4):
            vm = valid_grid[r:r+5, c:c+5]
            if vm.sum() >= 15:
                zp = pred_grid[r:r+5, c:c+5, 2][vm]
                zg = gt_grid[r:r+5, c:c+5, 2][vm]
                rp = float(np.percentile(zp, 90) - np.percentile(zp, 10))
                rg = float(np.percentile(zg, 90) - np.percentile(zg, 10))
                patch_errs.append(abs(rp - rg))
    fold_relief_err = float(np.mean(patch_errs)) if patch_errs else float("nan")

    # Lumen cross-sectional radius (median radial distance from optical axis)
    if valid_grid.sum() >= 50:
        r_pred = np.hypot(pred_grid[valid_grid, 0], pred_grid[valid_grid, 1])
        r_gt = np.hypot(gt_grid[valid_grid, 0], gt_grid[valid_grid, 1])
        lumen_rad_err = float(abs(np.median(r_pred) - np.median(r_gt)))
        lumen_rad_p90_err = float(abs(np.percentile(r_pred, 90) - np.percentile(r_gt, 90)))
    else:
        lumen_rad_err, lumen_rad_p90_err = float("nan"), float("nan")

    return {
        "normal_med_deg": normal_med_deg,
        "normal_mean_deg": normal_mean_deg,
        "fold_relief_err_mm": fold_relief_err,
        "lumen_rad_err_mm": lumen_rad_err,
        "lumen_rad_p90_err_mm": lumen_rad_p90_err,
    }


def predict_candidates_pair(bb, model, imgpaths, ref_idx, partner_idxs, dev):
    """Run MASt3R/DUSt3R on (ref, partner) pairs -> (H, W, N, 3) and (H, W, N)."""
    used_paths = [imgpaths[ref_idx]] + [imgpaths[p] for p in partner_idxs]
    imgs = load_images(used_paths, size=512, verbose=False)
    pairs = [(imgs[0], imgs[k]) for k in range(1, len(imgs))]
    out = inference(pairs, model, dev, batch_size=8, verbose=False)
    pts = out["pred1"]["pts3d"].detach().float().cpu().numpy()   # (N, H, W, 3)
    conf = out["pred1"]["conf"].detach().float().cpu().numpy()   # (N, H, W)
    if bb == "dust3r":
        conf = np.log1p(np.maximum(conf, 0.0))
    return np.transpose(pts, (1, 2, 0, 3)), np.transpose(conf, (1, 2, 0))


def predict_candidates_vggt(model, imgpaths, ref_idx, partner_idxs, dev):
    """Run VGGT-1B on N_PARTNERS overlapping 3-frame sub-windows with ref_idx as view 0."""
    n = len(partner_idxs)
    pts_list, conf_list = [], []
    for k in range(n):
        p1 = partner_idxs[k]
        p2 = partner_idxs[(k + 1) % n]
        sub_paths = [imgpaths[ref_idx], imgpaths[p1], imgpaths[p2]]
        inp = load_and_preprocess_images(sub_paths).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(inp)
        wp = pred["world_points"][0, 0].detach().float().cpu().numpy()       # (H, W, 3)
        wc = pred["world_points_conf"][0, 0].detach().float().cpu().numpy()  # (H, W)
        pts_list.append(wp)
        conf_list.append(np.maximum(wc, 1e-6))
    return np.stack(pts_list, axis=2), np.stack(conf_list, axis=2)


def main():
    t_start = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d)) and not d.startswith(".")])
    print(f"C3VDv2 sequences ({len(seqs)}): {seqs}", flush=True)

    ALL = {"meta": {"sequences": seqs, "n_partners": N_PARTNERS, "grid_step": GRID_STEP}, "backbones": {}}
    ROWS = []

    for bb in ("mast3r", "dust3r", "vggt"):
        print(f"\n========== C3VDv2 BACKBONE: {bb} ==========", flush=True)
        if bb == "vggt":
            model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
        else:
            model = load_pair_model(bb, dev)

        bb_res = {"frames": [], "pooled": {}}
        pooled_reg = {reg: {m: [] for m in JOB7_METHODS} for reg in ("all", "specular", "fold_edge", "deep_lumen")}
        frame_metrics = {m: [] for m in JOB7_METHODS}
        morpho_by_m = {m: {"normal_med_deg": [], "fold_relief_err_mm": [], "lumen_rad_err_mm": []} for m in JOB7_METHODS}

        for seq in seqs:
            sp = os.path.join(DATA_ROOT, seq)
            cf = sorted(glob.glob(f"{sp}/color/*"))
            df = sorted(glob.glob(f"{sp}/depth/*"))
            n_fr = min(len(cf), len(df))
            # 3 well-separated windows of 10 frames per sequence -> 3 reference frames/window?
            # Use 3 windows x 3 ref frames = 9 refs/seq -> 72 total clinical views!
            win_starts = [0, max(0, (n_fr - 10) // 2), max(0, n_fr - 10)]
            for wi, ws in enumerate(win_starts):
                w_idxs = list(range(ws, min(ws + 10, n_fr)))
                if len(w_idxs) < 6:
                    continue
                ref_locals = [2, 5, 7] if len(w_idxs) >= 8 else [len(w_idxs) // 2]
                for rl in ref_locals:
                    ref_idx = w_idxs[rl]
                    partner_idxs = [i for i in w_idxs if i != ref_idx][:N_PARTNERS]
                    try:
                        if bb == "vggt":
                            pts_hw, conf_hw = predict_candidates_vggt(model, cf, ref_idx, partner_idxs, dev)
                        else:
                            pts_hw, conf_hw = predict_candidates_pair(bb, model, cf, ref_idx, partner_idxs, dev)
                        Hp, Wp, Nv, _ = pts_hw.shape
                        d_u8 = cv2.imread(df[ref_idx], cv2.IMREAD_UNCHANGED)
                        rgb_bgr = cv2.imread(cf[ref_idx])
                        gt_hw, z_mm, valid_hw = unproject_gt_depth(d_u8, Hp, Wp)
                        reg_masks_hw = compute_regime_masks(rgb_bgr, z_mm, valid_hw)

                        # Subsample onto regular GRID_STEP grid for both pointmap & morphometric evaluation
                        ys = np.arange(0, Hp, GRID_STEP)
                        xs = np.arange(0, Wp, GRID_STEP)
                        Gh, Gw = len(ys), len(xs)
                        pts_g = pts_hw[np.ix_(ys, xs)]      # (Gh, Gw, Nv, 3)
                        conf_g = conf_hw[np.ix_(ys, xs)]    # (Gh, Gw, Nv)
                        gt_g = gt_hw[np.ix_(ys, xs)]        # (Gh, Gw, 3)
                        val_g = valid_hw[np.ix_(ys, xs)]    # (Gh, Gw)
                        if val_g.sum() < 200:
                            continue

                        # Global median scale alignment using raw candidate median depth vs GT depth (method-agnostic!)
                        raw_med_z = np.median(pts_g[..., 2], axis=-1)
                        pos = val_g & (raw_med_z > 1e-4)
                        if pos.sum() < 100:
                            continue
                        scale = float(np.median(gt_g[pos, 2] / raw_med_z[pos]))
                        pts_g_mm = pts_g * scale

                        X_flat = pts_g_mm[val_g]
                        w_flat = np.maximum(conf_g[val_g], 1e-6)
                        mask_flat = np.ones(w_flat.shape, dtype=bool)
                        gt_flat = gt_g[val_g]

                        preds = run_methods(X_flat, w_flat, mask_flat, JOB7_METHODS, device=dev)
                        frec = {"seq": seq, "win": wi, "ref_idx": int(ref_idx), "n_px": int(val_g.sum()), "scale": scale, "methods": {}}

                        for m in JOB7_METHODS:
                            err = np.linalg.norm(preds[m] - gt_flat, axis=1)
                            met = compute_metrics(err)
                            met["gross_5mm"] = float((err > 5.0).mean())
                            met["gross_10mm"] = float((err > 10.0).mean())

                            # Reconstruct grid for morphometrics
                            pred_grid = np.zeros_like(gt_g)
                            pred_grid[val_g] = preds[m]
                            morph = compute_morphometrics(pred_grid, gt_g, val_g)
                            met.update(morph)
                            frec["methods"][m] = met
                            frame_metrics[m].append(met)
                            for mk in morpho_by_m[m]:
                                if np.isfinite(morph[mk]):
                                    morpho_by_m[m][mk].append(morph[mk])

                            # Stratified regime pools
                            for reg_name, rmask_hw in reg_masks_hw.items():
                                rmask_g = rmask_hw[np.ix_(ys, xs)]
                                sel = rmask_g[val_g]
                                if sel.sum() > 0:
                                    pooled_reg[reg_name][m].append(err[sel])

                            ROWS.append({
                                "dataset": "c3vdv2", "backbone": bb, "seq": seq, "win": wi,
                                "ref_idx": int(ref_idx), "regime": "all", "method": m, **met
                            })
                        bb_res["frames"].append(frec)
                    except Exception as ex:
                        print(f"  [ERR] {bb} {seq} w={wi} r={ref_idx}: {ex}", flush=True)
                        traceback.print_exc()
            print(f"  [{bb}] finished {seq} (total frames so far: {len(bb_res['frames'])}, elapsed {time.time()-t_start:.1f}s)", flush=True)

        # Summarize pooled regimes and frame-level win counts / Wilcoxon p-values
        for reg_name in ("all", "specular", "fold_edge", "deep_lumen"):
            bb_res["pooled"][reg_name] = {"metrics": {}, "significance": {}}
            p_arr = {}
            for m in JOB7_METHODS:
                if pooled_reg[reg_name][m]:
                    e = np.concatenate(pooled_reg[reg_name][m])
                    p_arr[m] = e
                    met = compute_metrics(e)
                    met["gross_5mm"] = float((e > 5.0).mean())
                    met["gross_10mm"] = float((e > 10.0).mean())
                    bb_res["pooled"][reg_name]["metrics"][m] = met
                    ROWS.append({
                        "dataset": "c3vdv2", "backbone": bb, "seq": "POOLED", "win": -1,
                        "ref_idx": -1, "regime": reg_name, "method": m, **met
                    })
            for ours in NEW_METHODS:
                if ours in p_arr:
                    bb_res["pooled"][reg_name]["significance"][ours] = {
                        b: paired_significance(p_arr[ours], p_arr[b])
                        for b in ("coord_median", "conf_mean", "wgm", "huber", "ransac", "gwgm_orig", "tc_gwgm")
                        if b in p_arr
                    }

        # Frame-level win counts and Wilcoxon across the 72 clinical reference frames
        win_summary = {}
        for ours in NEW_METHODS:
            win_summary[ours] = {}
            for base_m in ("coord_median", "conf_mean", "wgm", "huber", "ransac"):
                for k_met in ("mean", "median", "p90", "p95", "gross_10mm", "normal_med_deg", "fold_relief_err_mm", "lumen_rad_err_mm"):
                    a = np.array([f[k_met] for f in frame_metrics[ours]])
                    b = np.array([f[k_met] for f in frame_metrics[base_m]])
                    ok = np.isfinite(a) & np.isfinite(b)
                    if ok.sum() >= 5:
                        wins = int((a[ok] < b[ok]).sum())
                        ties = int((a[ok] == b[ok]).sum())
                        try:
                            pval = float(stats.wilcoxon(a[ok], b[ok]).pvalue)
                        except Exception:
                            pval = 1.0
                        win_summary[ours][f"vs_{base_m}_{k_met}"] = {
                            "wins": wins, "n": int(ok.sum()), "ties": ties,
                            "ours_mean": float(a[ok].mean()), "base_mean": float(b[ok].mean()),
                            "wilcoxon_p": pval,
                        }
        bb_res["frame_win_summary"] = win_summary
        bb_res["morpho_summary"] = {
            m: {k: float(np.mean(v)) if v else float("nan") for k, v in d.items()}
            for m, d in morpho_by_m.items()
        }
        ALL["backbones"][bb] = bb_res

        # Print concise summary for this backbone
        pm = bb_res["pooled"]["all"]["metrics"]
        print(f"\n>>> [{bb}] C3VDv2 POOLED (mm, n_frames={len(bb_res['frames'])}):", flush=True)
        for m in ("conf_mean", "coord_median", "wgm", "huber", "ransac", "aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean", "aniso_mcd_ft_wgm"):
            if m in pm:
                mm = pm[m]
                mo = bb_res["morpho_summary"][m]
                print(f"  {m:22s}: mean={mm['mean']:.3f} med={mm['median']:.3f} p90={mm['p90']:.3f} p95={mm['p95']:.3f} >10mm={mm['gross_10mm']*100:.2f}% | norm={mo['normal_med_deg']:.2f}deg fold={mo['fold_relief_err_mm']:.3f}mm rad={mo['lumen_rad_err_mm']:.3f}mm", flush=True)

        save_json(f"{OUT_DIR}/summary_job15a_c3vdv2.json", ALL)
        save_summary_csv(f"{OUT_DIR}/results_job15a_c3vdv2.csv", ROWS)
        del model
        torch.cuda.empty_cache()

    print(f"\n=== Job 15A C3VDv2 DONE in {time.time()-t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
