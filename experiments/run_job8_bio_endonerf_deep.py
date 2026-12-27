import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 8: Deep biomedical diagnostics on EndoNeRF (cutting_tissues_twice, pulling_soft_tissues), MASt3R/DUSt3R/VGGT.
1. Diagnose pulling vs cutting: per-pixel GT depth temporal std/range (intrinsic deformation) and GT tool occupancy.
   Tissue regimes: static background, deforming soft tissue, heavy tool occlusion (tool_frac >= 0.25), wet specular.
2. Zero-shot mask-free separation of extrinsic tool occlusion vs intrinsic elastic deformation using
   strict 50%-core anisotropic covariance + gate signals: suppression rate, Mahalanobis jump ratio,
   lag-1 autocorrelation & kurtosis of temporal residuals, principal-axis / camera-ray alignment.
3. Deformation-aware short-window fusion, W in {5, 9, 15} (+ full clip), including aniso_mcd estimators.
4. Large-font figures (PNG + PDF).
Candidate stacks are built exactly as in job4 (same frames, same per-frame prediction, same GT tissue reference).
"""
import os
import sys
import time
import traceback
import numpy as np
import torch
import cv2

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

from experiments import run_job4_endonerf_bio as J4
from hltgeo.exp_common import compute_metrics, batched_ft_diagnostics
from hltgeo.round2_common import NEW_METHODS, run_methods, diag_numpy, save_json, save_summary_csv, set_large_fonts, save_fig, safe_auc

plt = set_large_fonts()
OUT_DIR = f"{RESULTS_ROOT}/job8"
os.makedirs(OUT_DIR, exist_ok=True)
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

METHODS8 = ["conf_mean", "coord_median", "gwgm_orig", "tc_gwgm", "core_ft_mean",
            "aniso_mcd_tukey_wgm", "aniso_mcd_ft_mean"]
ALL = {}
ROWS = []


def flush():
    save_json(f"{OUT_DIR}/summary_job8.json", ALL)
    save_summary_csv(f"{OUT_DIR}/results_job8.csv", ROWS)


def build_stack(bb, model, imgpaths, dev):
    """Same per-frame pointmap stack as job4."""
    if bb in ("mast3r", "dust3r"):
        images = load_images(imgpaths, size=512, verbose=False)
        pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
        out = inference(pairs, model, dev, batch_size=8, verbose=False)
        v1, p1 = out["view1"], out["pred1"]

        def get(d, k, idx):
            x = d[k][idx]
            return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

        nP = len(p1["pts3d"]) if isinstance(p1["pts3d"], (list, tuple)) else p1["pts3d"].shape[0]
        by_view = {i: [] for i in range(len(imgpaths))}
        for idx in range(nP):
            a = int(get(v1, "idx", idx))
            by_view[a].append((get(p1, "pts3d", idx), get(p1, "conf", idx)))
        pts_list, conf_list = [], []
        for a in range(len(imgpaths)):
            if not by_view[a]:
                continue
            pts_list.append(by_view[a][0][0])
            conf_list.append(by_view[a][0][1])
        return np.stack(pts_list, axis=0), np.stack(conf_list, axis=0)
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
    return dep, np.maximum(dcf, 1e-6), "vggt_depth"


def lag1_autocorr(R):
    """R [M, S, 3] residuals -> lag-1 autocorrelation of the residual sequence (flattened over dims)."""
    Rc = R - R.mean(axis=1, keepdims=True)
    num = (Rc[:, 1:] * Rc[:, :-1]).sum(axis=(1, 2))
    den = (Rc ** 2).sum(axis=(1, 2)) + 1e-12
    return num / den


def kurtosis(x):
    xc = x - x.mean(axis=1, keepdims=True)
    v = (xc ** 2).mean(axis=1) + 1e-12
    return (xc ** 4).mean(axis=1) / v ** 2


def analyze_clip(bb, model, clip, dev):
    imgpaths, gt_deps, gt_gms, rgbs, (H0, W0, F0, CX0, CY0) = J4.load_endonerf_clip(clip, nfr=J4.NFR)
    st = build_stack(bb, model, imgpaths, dev)
    if len(st) == 3:
        dep, conf_stack, _ = st
        S, Hs, Ws = dep.shape
        fx, fy = F0 * (Ws / float(W0)), F0 * (Hs / float(H0))
        cx, cy = CX0 * (Ws / float(W0)), CY0 * (Hs / float(H0))
        yy, xx = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing="ij")
        pts_stack = np.zeros((S, Hs, Ws, 3), dtype=np.float32)
        for s in range(S):
            pts_stack[s, :, :, 0] = (xx - cx) / fx * dep[s]
            pts_stack[s, :, :, 1] = (yy - cy) / fy * dep[s]
            pts_stack[s, :, :, 2] = dep[s]
    else:
        pts_stack, conf_stack = st
    S, Hs, Ws, _ = pts_stack.shape
    gt_deps_r = np.stack([cv2.resize(d, (Ws, Hs), interpolation=cv2.INTER_NEAREST) for d in gt_deps], axis=0)
    gt_gms_r = np.stack([cv2.resize(g.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0 for g in gt_gms], axis=0)
    spec_r = np.stack([J4.detect_specular_mask(cv2.resize(r, (Ws, Hs), interpolation=cv2.INTER_AREA)) for r in rgbs], axis=0)
    valid_tissue = (gt_deps_r > 5.0) & (~gt_gms_r) & (pts_stack[..., 2] > 1e-3)
    scale_mm = float(np.median(gt_deps_r[valid_tissue] / pts_stack[..., 2][valid_tissue]))
    pts_mm = pts_stack * scale_mm
    fx, fy = F0 * (Ws / float(W0)), F0 * (Hs / float(H0))
    cx, cy = CX0 * (Ws / float(W0)), CY0 * (Hs / float(H0))
    yy, xx = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing="ij")
    gt_pts_all = np.stack([(xx[None] - cx) / fx * gt_deps_r, (yy[None] - cy) / fy * gt_deps_r, gt_deps_r], axis=-1)
    valid_gt_tissue = (gt_deps_r > 5.0) & (~gt_gms_r)
    has_tissue_gt = valid_gt_tissue.sum(axis=0) >= 3
    gt_tissue_3d = np.stack([np.nanmedian(np.where(valid_gt_tissue, gt_pts_all[..., c], np.nan), axis=0) for c in range(3)], axis=-1)
    py_v, px_v = np.where(has_tissue_gt)
    X_all = pts_mm[:, py_v, px_v, :].transpose(1, 0, 2).astype(np.float64)
    w_all = np.maximum(conf_stack[:, py_v, px_v].T, 1e-6).astype(np.float64)
    gt_all = gt_tissue_3d[py_v, px_v]
    M = len(X_all)
    tool_seq = gt_gms_r[:, py_v, px_v].T            # [M, S]
    tool_frac = tool_seq.mean(axis=1)
    spec_any = spec_r[:, py_v, px_v].any(axis=0)
    gtd = gt_deps_r[:, py_v, px_v].T.astype(np.float64)   # [M, S] mm
    gtd_valid = valid_gt_tissue[:, py_v, px_v].T
    gt_std = np.zeros(M)
    gt_range = np.zeros(M)
    for i in range(M):
        v = gtd[i][gtd_valid[i]]
        if len(v) >= 2:
            gt_std[i] = np.std(v)
            gt_range[i] = v.max() - v.min()
    res = {"n_pixels": int(M), "n_frames": int(S), "scale_mm": scale_mm}

    # ---------------- 1. tissue regimes
    low_tool = tool_frac < 0.25
    q_lo = float(np.percentile(gt_std[low_tool], 50)) if low_tool.any() else 0.0
    q_hi = float(np.percentile(gt_std[low_tool], 75)) if low_tool.any() else 0.0
    regimes = {
        "static_background": low_tool & (gt_std <= q_lo),
        "deforming_soft_tissue": low_tool & (gt_std >= q_hi),
        "heavy_tool_occlusion": tool_frac >= 0.25,
        "wet_specular": spec_any,
        "overall": np.ones(M, bool),
    }
    res["regime_definition"] = {
        "gt_depth_temporal_std_median_lowtool_mm": q_lo,
        "gt_depth_temporal_std_p75_lowtool_mm": q_hi,
        "counts": {k: int(v.sum()) for k, v in regimes.items()},
        "mean_gt_std_mm": {k: float(np.mean(gt_std[v])) if v.any() else None for k, v in regimes.items()},
        "mean_gt_range_mm": {k: float(np.mean(gt_range[v])) if v.any() else None for k, v in regimes.items()},
        "mean_tool_frac": {k: float(np.mean(tool_frac[v])) if v.any() else None for k, v in regimes.items()},
        "clip_tool_occupancy_overall": float(tool_frac.mean()),
        "clip_gt_std_mean_mm": float(gt_std.mean()),
        "clip_gt_std_median_mm": float(np.median(gt_std)),
        "clip_gt_range_median_mm": float(np.median(gt_range)),
    }
    mask_all = np.ones(w_all.shape, dtype=bool)
    preds = run_methods(X_all, w_all, mask_all, METHODS8, device=dev)
    errs = {m: np.linalg.norm(preds[m] - gt_all, axis=1) for m in METHODS8}
    res["regime_errors_mm"] = {}
    for rn, rm in regimes.items():
        if rm.sum() < 20:
            continue
        res["regime_errors_mm"][rn] = {}
        for m in METHODS8:
            met = compute_metrics(errs[m][rm], thr1=5.0, thr2=10.0)
            res["regime_errors_mm"][rn][m] = met
            ROWS.append({"backbone": bb, "clip": clip, "analysis": "regime_full_clip", "regime": rn, "method": m, **met})

    # ---------------- 2. zero-shot separation signals
    dg = diag_numpy(X_all, w_all, mask_all, device=dev, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm")
    with torch.no_grad():
        dft = batched_ft_diagnostics(torch.as_tensor(X_all, dtype=torch.float32, device=dev),
                                     torch.as_tensor(w_all, dtype=torch.float32, device=dev))
        supp_ft = dft["suppression"].cpu().numpy()
    anchor = dg["anchor"]
    R = X_all - anchor[:, None, :]
    rnorm = np.linalg.norm(R, axis=2)
    ray = gt_all / (np.linalg.norm(gt_all, axis=1, keepdims=True) + 1e-12)
    cos_align = np.abs((dg["v1"] * ray).sum(axis=1))
    # residual component along ray vs lateral, temporal variability
    along = np.abs((R * ray[:, None, :]).sum(axis=2))
    lat = np.linalg.norm(R - (R * ray[:, None, :]).sum(axis=2)[..., None] * ray[:, None, :], axis=2)
    signals = {
        "aniso_gate_suppression_rate": dg["supp_rate"],
        "ft_gate_suppression_rate": supp_ft.mean(axis=1),
        "mahalanobis_jump_ratio": dg["jump_ratio"],
        "temporal_lag1_autocorr_residual": lag1_autocorr(R),
        "neg_temporal_lag1_autocorr_residual": -lag1_autocorr(R),
        "temporal_kurtosis_residual_norm": kurtosis(rnorm),
        "principal_axis_ray_alignment": cos_align,
        "anisotropy_lam1_over_lam2": dg["lam1_over_lam2"],
        "cluster_dispersion_s": dg["scale_s"],
        "aniso_volume": dg["aniso_volume"],
        "temporal_std_residual_along_ray": along.std(axis=1),
        "temporal_std_residual_lateral": lat.std(axis=1),
        "raw_backbone_inv_conf_mean": 1.0 / np.mean(w_all, axis=1),
    }
    y_tool = tool_frac >= 0.25
    y_deform = regimes["deforming_soft_tissue"]
    res["zero_shot_separation"] = {
        "tool_detection_all_pixels": {k: safe_auc(y_tool, v) for k, v in signals.items()},
        "deformation_detection_among_low_tool_pixels": {k: safe_auc(y_deform[low_tool], v[low_tool]) for k, v in signals.items()},
        "tool_vs_deforming_only": {},
    }
    sel = y_tool | y_deform
    for k, v in signals.items():
        res["zero_shot_separation"]["tool_vs_deforming_only"][k] = safe_auc(y_tool[sel], v[sel])
    res["signal_means_by_regime"] = {rn: {k: float(np.mean(v[rm])) if rm.any() else None for k, v in signals.items()}
                                     for rn, rm in regimes.items()}
    for task in ("tool_detection_all_pixels", "deformation_detection_among_low_tool_pixels", "tool_vs_deforming_only"):
        for k, v in res["zero_shot_separation"][task].items():
            ROWS.append({"backbone": bb, "clip": clip, "analysis": task, "signal": k, **v})

    # ---------------- 3. temporal windows
    res["temporal_windows"] = {}
    for W in (5, 9, 15, S):
        if W > S:
            continue
        starts = list(range(0, S - W + 1, max(1, W // 3)))
        wres = {"n_windows": len(starts), "starts": starts}
        per_m = {m: [] for m in METHODS8}
        per_reg = {rn: {m: [] for m in METHODS8} for rn in regimes}
        for s0 in starts:
            Xw = X_all[:, s0:s0 + W]
            ww = w_all[:, s0:s0 + W]
            # GT reference for this window: median non-tool GT tissue within the window (fallback clip median)
            vw = valid_gt_tissue[s0:s0 + W][:, py_v, px_v].T
            gtw = np.zeros_like(gt_all)
            gw_pts = gt_pts_all[s0:s0 + W][:, py_v, px_v].transpose(1, 0, 2)
            for c in range(3):
                vals = np.where(vw, gw_pts[..., c], np.nan)
                with np.errstate(all="ignore"):
                    med = np.nanmedian(vals, axis=1)
                gtw[:, c] = np.where(np.isfinite(med) & (vw.sum(1) >= 2), med, gt_all[:, c])
            pw = run_methods(Xw, ww, np.ones(ww.shape, bool), METHODS8, device=dev)
            for m in METHODS8:
                e = np.linalg.norm(pw[m] - gtw, axis=1)
                per_m[m].append(e)
                for rn, rm in regimes.items():
                    per_reg[rn][m].append(e[rm])
        wres["overall"] = {}
        for m in METHODS8:
            met = compute_metrics(np.concatenate(per_m[m]), thr1=5.0, thr2=10.0)
            wres["overall"][m] = met
            ROWS.append({"backbone": bb, "clip": clip, "analysis": "temporal_window", "window": W, "regime": "overall", "method": m, **met})
        wres["by_regime"] = {}
        for rn in regimes:
            if regimes[rn].sum() < 20:
                continue
            wres["by_regime"][rn] = {}
            for m in METHODS8:
                met = compute_metrics(np.concatenate(per_reg[rn][m]), thr1=5.0, thr2=10.0)
                wres["by_regime"][rn][m] = met
                ROWS.append({"backbone": bb, "clip": clip, "analysis": "temporal_window", "window": W, "regime": rn, "method": m, **met})
        res["temporal_windows"][f"W{W}"] = wres

    maps = {"py": py_v, "px": px_v, "Hs": Hs, "Ws": Ws, "gt_std": gt_std, "tool_frac": tool_frac,
            "supp": dg["supp_rate"], "cos": cos_align, "rgb": cv2.resize(rgbs[S // 2], (Ws, Hs), interpolation=cv2.INTER_AREA)}
    return res, maps


def to_img(mp, key):
    img = np.full((mp["Hs"], mp["Ws"]), np.nan)
    img[mp["py"], mp["px"]] = mp[key]
    return img


def make_figures(maps_all):
    bbs = ["mast3r", "dust3r", "vggt"]
    clips = J4.CLIPS
    # Fig 1: GT deformation vs tool occupancy maps
    fig, axes = plt.subplots(2, 3, figsize=(19, 11))
    for ci, clip in enumerate(clips):
        mp = maps_all.get(("mast3r", clip))
        if mp is None:
            continue
        axes[ci, 0].imshow(mp["rgb"])
        axes[ci, 0].set_title(f"{clip.replace('_', ' ')}: RGB")
        im1 = axes[ci, 1].imshow(to_img(mp, "gt_std"), cmap="viridis")
        axes[ci, 1].set_title("GT depth temporal std (mm)")
        cb = plt.colorbar(im1, ax=axes[ci, 1], fraction=0.046)
        cb.ax.tick_params(labelsize=13)
        im2 = axes[ci, 2].imshow(to_img(mp, "tool_frac"), cmap="magma", vmin=0, vmax=1)
        axes[ci, 2].set_title("GT tool occupancy (fraction)")
        cb = plt.colorbar(im2, ax=axes[ci, 2], fraction=0.046)
        cb.ax.tick_params(labelsize=13)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("EndoNeRF: intrinsic tissue deformation vs extrinsic tool occlusion")
    plt.tight_layout()
    save_fig(fig, f"{OUT_DIR}/fig_job8_deformation_vs_tool_maps")

    # Fig 2: regime median errors per backbone/clip
    fig, axes = plt.subplots(2, 3, figsize=(22, 12), sharey=False)
    reg_names = ["static_background", "deforming_soft_tissue", "heavy_tool_occlusion", "wet_specular"]
    colors = plt.cm.tab10(np.linspace(0, 1, len(METHODS8)))
    for ci, clip in enumerate(clips):
        for bi, bb in enumerate(bbs):
            ax = axes[ci, bi]
            r = ALL.get(bb, {}).get(clip, {}).get("regime_errors_mm", {})
            rn_ok = [rn for rn in reg_names if rn in r]
            x = np.arange(len(rn_ok))
            bw = 0.8 / len(METHODS8)
            for mi, m in enumerate(METHODS8):
                vals = [r[rn][m]["median"] for rn in rn_ok]
                ax.bar(x + (mi - len(METHODS8) / 2 + 0.5) * bw, vals, bw, label=m, color=colors[mi])
            ax.set_xticks(x)
            ax.set_xticklabels([rn.replace("_", "\n") for rn in rn_ok], fontsize=13)
            ax.set_title(f"{bb.upper()} | {clip.replace('_', ' ')}")
            ax.set_ylabel("Median 3D error (mm)")
            ax.grid(axis="y", alpha=0.3)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(METHODS8), bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Median error by tissue regime (full clip)")
    plt.tight_layout()
    save_fig(fig, f"{OUT_DIR}/fig_job8_regime_errors")

    # Fig 3: window sweep + separation AUROC
    fig, axes = plt.subplots(2, 3, figsize=(22, 12))
    for ci, clip in enumerate(clips):
        ax = axes[0, ci]
        for mi, m in enumerate(METHODS8):
            xs, ys = [], []
            for wk, wr in ALL.get("mast3r", {}).get(clip, {}).get("temporal_windows", {}).items():
                xs.append(int(wk[1:]))
                ys.append(wr["overall"][m]["median"])
            if xs:
                o = np.argsort(xs)
                ax.plot(np.array(xs)[o], np.array(ys)[o], marker="o", ms=9, label=m, color=colors[mi])
        ax.set_title(f"MASt3R | {clip.replace('_', ' ')}: window sweep")
        ax.set_xlabel("Temporal window W (frames)")
        ax.set_ylabel("Median 3D error (mm)")
        ax.grid(alpha=0.3)
    axes[0, 2].axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[0, 2].legend(h, l, loc="center", fontsize=15)
    sig_keys = ["aniso_gate_suppression_rate", "mahalanobis_jump_ratio", "neg_temporal_lag1_autocorr_residual",
                "temporal_kurtosis_residual_norm", "principal_axis_ray_alignment", "raw_backbone_inv_conf_mean"]
    for ti, task in enumerate(("tool_detection_all_pixels", "deformation_detection_among_low_tool_pixels")):
        ax = axes[1, ti]
        labels, vals = [], []
        for bb in bbs:
            for clip in clips:
                d = ALL.get(bb, {}).get(clip, {}).get("zero_shot_separation", {}).get(task, {})
                if d:
                    labels.append(f"{bb}\n{clip.split('_')[0]}")
                    vals.append([d[k]["auroc"] if d[k]["auroc"] is not None else np.nan for k in sig_keys])
        if vals:
            vals = np.array(vals)
            x = np.arange(len(labels))
            bw = 0.8 / len(sig_keys)
            for ki, k in enumerate(sig_keys):
                ax.bar(x + (ki - len(sig_keys) / 2 + 0.5) * bw, vals[:, ki], bw, label=k.replace("_", " "))
            ax.axhline(0.5, color="k", ls="--", lw=1.5)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=13)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("AUROC")
        ax.set_title("Zero-shot tool detection" if ti == 0 else "Zero-shot deformation detection")
    axes[1, 2].axis("off")
    h, l = axes[1, 0].get_legend_handles_labels()
    axes[1, 2].legend(h, l, loc="center", fontsize=14)
    fig.suptitle("EndoNeRF: deformation-aware windows and mask-free separation signals")
    plt.tight_layout()
    save_fig(fig, f"{OUT_DIR}/fig_job8_windows_and_separation")


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job8] EndoNeRF deep diagnostics on {dev}", flush=True)
    maps_all = {}
    for bb in ("mast3r", "dust3r", "vggt"):
        print(f"\n[Job8] Loading {bb} ...", flush=True)
        if bb == "mast3r":
            model = AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval()
        elif bb == "dust3r":
            model = AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()
        else:
            model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
        ALL[bb] = {}
        for clip in J4.CLIPS:
            t1 = time.time()
            try:
                res, mp = analyze_clip(bb, model, clip, dev)
                ALL[bb][clip] = res
                maps_all[(bb, clip)] = mp
                rd = res["regime_definition"]
                print(f"  [{bb} {clip}] ({time.time()-t1:.1f}s) GT std median={rd['clip_gt_std_median_mm']:.2f}mm "
                      f"tool occ={rd['clip_tool_occupancy_overall']:.3f} counts={rd['counts']}", flush=True)
                for rn, rr in res["regime_errors_mm"].items():
                    print("     " + rn + ": " + ", ".join(f"{m}={rr[m]['median']:.2f}" for m in METHODS8), flush=True)
            except Exception as ex:
                print(f"  [ERROR] {bb} {clip}: {ex}", flush=True)
                traceback.print_exc()
            flush()
        del model
        torch.cuda.empty_cache()
    try:
        make_figures(maps_all)
    except Exception as ex:
        print(f"  [ERROR figures] {ex}", flush=True)
        traceback.print_exc()
    ALL["_runtime_s"] = time.time() - t0
    flush()
    print(f"\n[Job8] DONE in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
