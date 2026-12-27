import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 1: 7-Scenes Wide-Baseline Stride Sweep, Confidence Calibration, and Contamination Regimes.
Runs MASt3R metric & DUSt3R across all 7 scenes x 4 strides (1, 5, 10, 20).
"""
import os
import sys
import time
import json
import traceback
import numpy as np
import torch
from PIL import Image

BASE = HLTGEO_ROOT

add_external_paths()

import mast3r.utils.path_to_dust3r  # noqa
from mast3r.model import AsymmetricMASt3R
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs

from hltgeo.exp_common import (
    METHOD_NAMES,
    run_all_methods_batched,
    compute_metrics,
    paired_significance,
    confidence_calibration,
    apply_contamination,
    save_json,
    save_summary_csv,
)

OUT_DIR = f"{RESULTS_ROOT}/job1_7scenes_wb"
os.makedirs(OUT_DIR, exist_ok=True)

SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
STRIDES = [1, 5, 10, 20]
NFR = 12
GRID_STEP = 8  # 8x8 pixel stride grid
FX = FY = 585.0
CX = 320.0
CY = 240.0
W0, H0 = 640, 480


def load_gt_frame(seq_dir, fi):
    d = np.array(Image.open(f"{seq_dir}/frame-{fi:06d}.depth.png")).astype(np.float64)
    P = np.loadtxt(f"{seq_dir}/frame-{fi:06d}.pose.txt")
    return d, P


def build_candidate_sets_7scenes(out, frames, seq_dir, grid_step=8, max_sets=12000):
    """Build per-pixel redundant 3D candidate sets across all views in the complete pair graph.
    For each view i, every directed pair (i, j) yields a prediction pts3d[i->j] in view i's camera frame.
    We calibrate global scale against GT depth, lift to world coordinates via GT pose P_i,
    and collect the N = (NFR - 1) predictions per valid pixel on an 8x8 stride grid.
    """
    v1 = out["view1"]
    p1 = out["pred1"]

    def get(d, k, idx):
        x = d[k][idx]
        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    nP = len(p1["pts3d"]) if isinstance(p1["pts3d"], (list, tuple)) else p1["pts3d"].shape[0]
    gt_cache = {fi: load_gt_frame(seq_dir, fi) for fi in frames}

    # Group pair indices by source view a
    by_view = {a: [] for a in range(len(frames))}
    for idx in range(nP):
        a = int(get(v1, "idx", idx))
        if a in by_view:
            by_view[a].append(idx)

    # Global scale calibration using top-20% confident predictions vs GT depth
    ratios = []
    rng = np.random.RandomState(0)
    for a, pids in by_view.items():
        if not pids:
            continue
        fi = frames[a]
        dmap, _ = gt_cache[fi]
        # Sample up to 3 pairs per view for scale
        for idx in pids[:3]:
            pts = get(p1, "pts3d", idx)
            conf = get(p1, "conf", idx)
            Hs, Ws = pts.shape[:2]
            sx, sy = W0 / float(Ws), H0 / float(Hs)
            thr = np.percentile(conf, 80)
            ys, xs = np.where(conf >= thr)
            if len(ys) == 0:
                continue
            pick = rng.choice(len(ys), min(200, len(ys)), replace=False)
            for k in pick:
                py, px = int(ys[k]), int(xs[k])
                u, v = min(W0 - 1, int(px * sx)), min(H0 - 1, int(py * sy))
                zg = dmap[v, u]
                if zg <= 0 or zg == 65535:
                    continue
                zg_m = zg / 1000.0
                zm = float(pts[py, px, 2])
                if 0.05 < zm < 15.0 and 0.05 < zg_m < 10.0:
                    ratios.append(zg_m / zm)
    scale = float(np.median(ratios)) if ratios else 1.0

    # Collect candidate sets on 8x8 pixel stride grid
    X_list, w_list, gt_list = [], [], []
    N_target = max(len(pids) for pids in by_view.values())
    if N_target < 4:
        return None, None, None, scale

    for a, pids in by_view.items():
        if len(pids) < 4:
            continue
        fi = frames[a]
        dmap, P = gt_cache[fi]
        R = P[:3, :3]
        t = P[:3, 3]
        pts_stack = []
        conf_stack = []
        for idx in pids:
            pts_stack.append(get(p1, "pts3d", idx) * scale)
            conf_stack.append(get(p1, "conf", idx))
        pts_stack = np.stack(pts_stack, axis=0)   # [K, Hs, Ws, 3]
        conf_stack = np.stack(conf_stack, axis=0)  # [K, Hs, Ws]
        K, Hs, Ws, _ = pts_stack.shape
        sx, sy = W0 / float(Ws), H0 / float(Hs)

        ys = np.arange(0, Hs, grid_step)
        xs = np.arange(0, Ws, grid_step)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        yy = yy.ravel()
        xx = xx.ravel()
        uu = np.clip((xx * sx).astype(int), 0, W0 - 1)
        vv = np.clip((yy * sy).astype(int), 0, H0 - 1)
        zg = dmap[vv, uu]
        valid = (zg > 0) & (zg != 65535)
        if not np.any(valid):
            continue
        yy, xx, uu, vv, zg = yy[valid], xx[valid], uu[valid], vv[valid], zg[valid] / 1000.0
        # GT world points [M_v, 3]
        gt_cam = np.stack([(uu - CX) / FX * zg, (vv - CY) / FY * zg, zg], axis=1)
        gt_w = gt_cam @ R.T + t[None, :]

        # Predicted world points [M_v, K, 3]
        cand_cam = pts_stack[:, yy, xx, :].transpose(1, 0, 2)  # [M_v, K, 3]
        cand_w = np.einsum("mkj,ij->mki", cand_cam, R) + t[None, None, :]
        cand_c = conf_stack[:, yy, xx].T  # [M_v, K]

        if K == N_target:
            X_list.append(cand_w)
            w_list.append(cand_c)
            gt_list.append(gt_w)

    if not X_list:
        return None, None, None, scale
    X_all = np.concatenate(X_list, axis=0)
    w_all = np.concatenate(w_list, axis=0)
    gt_all = np.concatenate(gt_list, axis=0)
    if len(X_all) > max_sets:
        idx = np.random.RandomState(123).choice(len(X_all), max_sets, replace=False)
        X_all, w_all, gt_all = X_all[idx], w_all[idx], gt_all[idx]
    return X_all, w_all, gt_all, scale


def main():
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job1] Starting on {dev} ({torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'})", flush=True)

    backbones = [
        ("mast3r", f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"),
        ("dust3r", "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"),
    ]

    all_results = {}
    csv_rows = []

    for bb_name, bb_ckpt in backbones:
        print(f"\n[Job1] Loading backbone: {bb_name} ...", flush=True)
        if bb_name == "mast3r":
            model = AsymmetricMASt3R.from_pretrained(bb_ckpt).to(dev).eval()
        else:
            model = AsymmetricCroCo3DStereo.from_pretrained(bb_ckpt).to(dev).eval()
        all_results[bb_name] = {}

        for stride in STRIDES:
            all_results[bb_name][f"stride_{stride}"] = {}
            agg_errs_stride = {m: [] for m in METHOD_NAMES}
            agg_raw_confs = []
            agg_raw_errs = []

            for scene in SCENES:
                t0 = time.time()
                seq_dir = f"{DATA_ROOT}/7scenes/{scene}/seq-01"
                frames = [i * stride for i in range(NFR)]
                imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames]
                imgpaths = [p for p in imgpaths if os.path.exists(p)]
                frames = [int(os.path.basename(p).split("-")[1].split(".")[0]) for p in imgpaths]
                if len(imgpaths) < 6:
                    print(f"  [SKIP] {bb_name} {scene} stride={stride}: only {len(imgpaths)} frames", flush=True)
                    continue
                try:
                    images = load_images(imgpaths, size=512, verbose=False)
                    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                    out = inference(pairs, model, dev, batch_size=8, verbose=False)
                    X, w, gt, scale = build_candidate_sets_7scenes(out, frames, seq_dir, grid_step=GRID_STEP)
                    if X is None:
                        continue
                    mask = np.ones(w.shape, dtype=bool)

                    # Raw per-prediction calibration stats
                    raw_errs = np.linalg.norm(X - gt[:, None, :], axis=2).ravel()
                    raw_confs = w.ravel()
                    cal = confidence_calibration(raw_confs, raw_errs, thr1=0.25, thr2=0.50)
                    agg_raw_confs.append(raw_confs[::4])
                    agg_raw_errs.append(raw_errs[::4])

                    # Evaluate clean natural predictions
                    preds = run_all_methods_batched(X, w, mask, device=dev)
                    scene_res = {
                        "n_sets": int(len(X)),
                        "n_views": int(X.shape[1]),
                        "scale": float(scale),
                        "calibration": cal,
                        "clean": {},
                    }
                    errs_clean = {}
                    for m in METHOD_NAMES:
                        e = np.linalg.norm(preds[m] - gt, axis=1)
                        errs_clean[m] = e
                        agg_errs_stride[m].append(e)
                        met = compute_metrics(e)
                        scene_res["clean"][m] = met
                        csv_rows.append({
                            "backbone": bb_name, "stride": stride, "scene": scene,
                            "regime": "clean", "method": m, **met,
                        })

                    # Contamination regimes on stride=10 and stride=20
                    if stride in (10, 20):
                        for reg in ("realistic_lowconf", "adv_20", "adv_40", "adv_unbounded_1e6"):
                            Xc, wc = apply_contamination(X[:4000], w[:4000], mask[:4000], regime=reg, seed=stride + len(scene))
                            gtc = gt[:4000]
                            pc = run_all_methods_batched(Xc, wc, mask[:4000], device=dev)
                            scene_res[reg] = {}
                            for m in METHOD_NAMES:
                                ec = np.linalg.norm(pc[m] - gtc, axis=1)
                                metc = compute_metrics(ec)
                                scene_res[reg][m] = metc
                                csv_rows.append({
                                    "backbone": bb_name, "stride": stride, "scene": scene,
                                    "regime": reg, "method": m, **metc,
                                })

                    # Save compact cache for stride=20 chess & stairs for interpretability
                    if stride == 20 and scene in ("chess", "stairs", "redkitchen") and bb_name == "mast3r":
                        np.savez_compressed(
                            f"{OUT_DIR}/cache_{bb_name}_{scene}_s{stride}.npz",
                            X=X[:3000].astype(np.float32),
                            w=w[:3000].astype(np.float32),
                            gt=gt[:3000].astype(np.float32),
                        )

                    all_results[bb_name][f"stride_{stride}"][scene] = scene_res
                    print(
                        f"  [{bb_name} s={stride:2d} {scene:10s}] n={len(X)} ({time.time()-t0:.1f}s) | "
                        f"med: cm={scene_res['clean']['coord_median']['median']:.4f}, "
                        f"mean={scene_res['clean']['conf_mean']['median']:.4f}, "
                        f"ft_mean={scene_res['clean']['ft_mean']['median']:.4f}, "
                        f"tc_gwgm={scene_res['clean']['tc_gwgm']['median']:.4f} | "
                        f"p90: cm={scene_res['clean']['coord_median']['p90']:.4f}, "
                        f"ft_mean={scene_res['clean']['ft_mean']['p90']:.4f}",
                        flush=True,
                    )
                except Exception as ex:
                    print(f"  [ERROR] {bb_name} {scene} s={stride}: {ex}", flush=True)
                    traceback.print_exc()

            # Aggregate across all 7 scenes for this stride
            if agg_errs_stride["ft_mean"]:
                pooled = {m: np.concatenate(agg_errs_stride[m]) for m in METHOD_NAMES}
                pooled_met = {m: compute_metrics(pooled[m]) for m in METHOD_NAMES}
                sig = {}
                for ours in ("ft_mean", "tc_gwgm", "aniso_ft_mean", "core_ft_mean"):
                    sig[ours] = {
                        base: paired_significance(pooled[ours], pooled[base])
                        for base in ("coord_median", "conf_mean", "wgm", "gwgm_orig")
                    }
                pooled_cal = confidence_calibration(
                    np.concatenate(agg_raw_confs), np.concatenate(agg_raw_errs)
                )
                all_results[bb_name][f"stride_{stride}"]["_POOLED_"] = {
                    "metrics": pooled_met,
                    "significance": sig,
                    "calibration": pooled_cal,
                }
                for m in METHOD_NAMES:
                    csv_rows.append({
                        "backbone": bb_name, "stride": stride, "scene": "POOLED",
                        "regime": "clean", "method": m, **pooled_met[m],
                    })
            save_json(f"{OUT_DIR}/results_7scenes_wb.json", all_results)
            save_summary_csv(f"{OUT_DIR}/summary_7scenes_wb.csv", csv_rows)

        del model
        torch.cuda.empty_cache()

    print(f"\n[Job1] DONE in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
