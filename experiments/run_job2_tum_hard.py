import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 2: TUM RGB-D Hard Natural Failure Regimes (Static, Dynamic Walking, Low-Texture).
Runs MASt3R metric, DUSt3R, and VGGT-1B on all 7 TUM RGB-D sequences.
Evaluates purely natural failures + contamination regimes + confidence calibration per regime.
"""
import os
import sys
import time
import traceback
from collections import defaultdict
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
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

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

OUT_DIR = f"{RESULTS_ROOT}/job2_tum_hard"
os.makedirs(OUT_DIR, exist_ok=True)

INTR = {
    "freiburg1": (517.3, 516.5, 318.6, 255.3),
    "freiburg2": (520.9, 521.0, 325.1, 249.7),
    "freiburg3": (535.4, 539.2, 320.1, 247.6),
}
DEPTH_SCALE = 5000.0
W0, H0 = 640, 480

SEQUENCES = [
    ("rgbd_dataset_freiburg1_xyz", "freiburg1", "static", 25),
    ("rgbd_dataset_freiburg2_xyz", "freiburg2", "static", 40),
    ("rgbd_dataset_freiburg3_long_office_household", "freiburg3", "static", 40),
    ("rgbd_dataset_freiburg3_walking_xyz", "freiburg3", "dynamic", 20),
    ("rgbd_dataset_freiburg3_walking_halfsphere", "freiburg3", "dynamic", 25),
    ("rgbd_dataset_freiburg3_nostructure_notexture_far", "freiburg3", "low_texture", 15),
    ("rgbd_dataset_freiburg3_structure_notexture_far", "freiburg3", "low_texture", 15),
]
NFR = 14


def read_list(fn):
    L = []
    with open(fn) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            p = ln.split()
            L.append((float(p[0]), p[1:]))
    return L


def associate_triplets(seq_dir, step=20, nfr=14):
    rgb = read_list(f"{seq_dir}/rgb.txt")
    dep = read_list(f"{seq_dir}/depth.txt")
    gt = read_list(f"{seq_dir}/groundtruth.txt")
    dep_ts = np.array([t for t, _ in dep])
    gt_ts = np.array([t for t, _ in gt])
    trip = []
    for t, rv in rgb:
        j = int(np.argmin(np.abs(dep_ts - t)))
        if abs(dep_ts[j] - t) > 0.025:
            continue
        k = int(np.argmin(np.abs(gt_ts - t)))
        if abs(gt_ts[k] - t) > 0.025:
            continue
        trip.append((rv[0], dep[j][1][0], gt[k][1]))
    # Adaptive step if sequence is short
    eff_step = min(step, max(1, len(trip) // max(nfr, 1)))
    sel = trip[::eff_step][:nfr]
    return sel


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


def load_tum_frames(seq_name, cam, step, nfr=NFR):
    seq_dir = f"{DATA_ROOT}/tum/{seq_name}"
    sel = associate_triplets(seq_dir, step=step, nfr=nfr)
    imgpaths = [f"{seq_dir}/{r}" for r, _, _ in sel]
    gtinfo = {}
    for idx, (_, d_rel, g_vals) in enumerate(sel):
        dm = np.array(Image.open(f"{seq_dir}/{d_rel}")).astype(np.float64) / DEPTH_SCALE
        gtinfo[idx] = (dm, quat_to_T(g_vals))
    return imgpaths, gtinfo, INTR[cam]


def build_sets_pairwise(out, gtinfo, intr, grid_step=8, max_sets=12000):
    FX, FY, CX, CY = intr
    v1, p1 = out["view1"], out["pred1"]

    def get(d, k, idx):
        x = d[k][idx]
        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    nP = len(p1["pts3d"]) if isinstance(p1["pts3d"], (list, tuple)) else p1["pts3d"].shape[0]
    by_view = defaultdict(list)
    for idx in range(nP):
        by_view[int(get(v1, "idx", idx))].append(idx)

    # Scale calibration
    ratios = []
    rng = np.random.RandomState(0)
    for a, pids in by_view.items():
        if a not in gtinfo:
            continue
        dm, _ = gtinfo[a]
        for idx in pids[:3]:
            pts = get(p1, "pts3d", idx)
            conf = get(p1, "conf", idx)
            Hs, Ws = pts.shape[:2]
            sx, sy = W0 / float(Ws), H0 / float(Hs)
            ys, xs = np.where(conf >= np.percentile(conf, 80))
            if len(ys) == 0:
                continue
            for k in rng.choice(len(ys), min(200, len(ys)), replace=False):
                py, px = int(ys[k]), int(xs[k])
                u, v = min(W0 - 1, int(px * sx)), min(H0 - 1, int(py * sy))
                zg = dm[v, u]
                zm = float(pts[py, px, 2])
                if 0.05 < zg < 8.0 and 0.05 < zm < 15.0:
                    ratios.append(zg / zm)
    scale = float(np.median(ratios)) if ratios else 1.0

    N_target = max(len(v) for v in by_view.values())
    X_list, w_list, gt_list = [], [], []
    for a, pids in by_view.items():
        if a not in gtinfo or len(pids) != N_target or N_target < 4:
            continue
        dm, P = gtinfo[a]
        R, t = P[:3, :3], P[:3, 3]
        pts_stack = np.stack([get(p1, "pts3d", idx) * scale for idx in pids], axis=0)
        conf_stack = np.stack([get(p1, "conf", idx) for idx in pids], axis=0)
        K, Hs, Ws, _ = pts_stack.shape
        sx, sy = W0 / float(Ws), H0 / float(Hs)
        yy, xx = np.meshgrid(np.arange(0, Hs, grid_step), np.arange(0, Ws, grid_step), indexing="ij")
        yy, xx = yy.ravel(), xx.ravel()
        uu = np.clip((xx * sx).astype(int), 0, W0 - 1)
        vv = np.clip((yy * sy).astype(int), 0, H0 - 1)
        zg = dm[vv, uu]
        valid = (zg > 0.05) & (zg < 8.0)
        if not np.any(valid):
            continue
        yy, xx, uu, vv, zg = yy[valid], xx[valid], uu[valid], vv[valid], zg[valid]
        gt_cam = np.stack([(uu - CX) / FX * zg, (vv - CY) / FY * zg, zg], axis=1)
        gt_w = gt_cam @ R.T + t[None, :]
        cand_cam = pts_stack[:, yy, xx, :].transpose(1, 0, 2)
        cand_w = np.einsum("mkj,ij->mki", cand_cam, R) + t[None, None, :]
        cand_c = conf_stack[:, yy, xx].T
        X_list.append(cand_w)
        w_list.append(cand_c)
        gt_list.append(gt_w)

    if not X_list:
        return None, None, None, None, scale
    X = np.concatenate(X_list, axis=0)
    w = np.concatenate(w_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    if len(X) > max_sets:
        idx = np.random.RandomState(42).choice(len(X), max_sets, replace=False)
        X, w, gt = X[idx], w[idx], gt[idx]
    mask = np.ones(w.shape, dtype=bool)
    return X, w, mask, gt, scale


def build_sets_vggt(pred, gtinfo, intr, vox=0.05, grid_step=6, max_sets=8000):
    """Build multi-view candidate sets from VGGT depth/world_points predictions via GT-voxel association."""
    FX, FY, CX, CY = intr
    def tonp(x):
        return x.detach().float().cpu().numpy()

    dep = tonp(pred["depth"])
    dcf = tonp(pred["depth_conf"])
    if dep.ndim == 5:
        dep = dep[0]
        dcf = dcf[0]
    if dep.shape[-1] == 1:
        dep = dep[..., 0]
    S, Hd, Wd = dep.shape
    sxg, syg = W0 / float(Wd), H0 / float(Hd)
    intr_pred = pred.get("intrinsic", None)
    if intr_pred is not None:
        intr_pred = tonp(intr_pred)
        if intr_pred.ndim == 4:
            intr_pred = intr_pred[0]

    # Scale calibration
    ratios = []
    rng = np.random.RandomState(0)
    for s in range(S):
        if s not in gtinfo:
            continue
        dm, _ = gtinfo[s]
        cf = dcf[s]
        ys, xs = np.where(cf >= np.percentile(cf, 80))
        if len(ys) == 0:
            continue
        for k in rng.choice(len(ys), min(200, len(ys)), replace=False):
            py, px = int(ys[k]), int(xs[k])
            u, v = min(W0 - 1, int(px * sxg)), min(H0 - 1, int(py * syg))
            zg = dm[v, u]
            zm = float(dep[s, py, px])
            if 0.05 < zg < 8.0 and 0.05 < zm < 15.0:
                ratios.append(zg / zm)
    scale = float(np.median(ratios)) if ratios else 1.0

    # Voxel-associated candidate sets keyed by GT 3D voxel
    buckets_X = defaultdict(list)
    buckets_w = defaultdict(list)
    buckets_gt = defaultdict(list)
    for s in range(S):
        if s not in gtinfo:
            continue
        dm, P = gtinfo[s]
        R, t = P[:3, :3], P[:3, 3]
        if intr_pred is not None:
            fx, fy, cx, cy = intr_pred[s, 0, 0], intr_pred[s, 1, 1], intr_pred[s, 0, 2], intr_pred[s, 1, 2]
        else:
            fx, fy = FX * (Wd / float(W0)), FY * (Hd / float(H0))
            cx, cy = CX * (Wd / float(W0)), CY * (Hd / float(H0))
        for py in range(0, Hd, grid_step):
            v = min(H0 - 1, int(py * syg))
            for px in range(0, Wd, grid_step):
                u = min(W0 - 1, int(px * sxg))
                zg = dm[v, u]
                zm = float(dep[s, py, px]) * scale
                if not (0.05 < zg < 8.0 and 0.05 < zm < 15.0):
                    continue
                gt_c = np.array([(u - CX) / FX * zg, (v - CY) / FY * zg, zg])
                gt_w = R @ gt_c + t
                pr_c = np.array([(px - cx) / fx * zm, (py - cy) / fy * zm, zm])
                pr_w = R @ pr_c + t
                key = (int(np.floor(gt_w[0] / vox)), int(np.floor(gt_w[1] / vox)), int(np.floor(gt_w[2] / vox)))
                buckets_X[key].append(pr_w)
                buckets_w[key].append(float(dcf[s, py, px]))
                buckets_gt[key].append(gt_w)

    valid_keys = [k for k, v in buckets_X.items() if len(v) >= 6]
    if not valid_keys:
        return None, None, None, None, scale
    if len(valid_keys) > max_sets:
        valid_keys = [valid_keys[i] for i in np.random.RandomState(42).choice(len(valid_keys), max_sets, replace=False)]
    max_n = min(32, max(len(buckets_X[k]) for k in valid_keys))
    M = len(valid_keys)
    X = np.zeros((M, max_n, 3), dtype=np.float64)
    w = np.zeros((M, max_n), dtype=np.float64)
    mask = np.zeros((M, max_n), dtype=bool)
    gt = np.zeros((M, 3), dtype=np.float64)
    for i, k in enumerate(valid_keys):
        arr_x = np.asarray(buckets_X[k][:max_n])
        arr_w = np.asarray(buckets_w[k][:max_n])
        nv = len(arr_x)
        X[i, :nv] = arr_x
        w[i, :nv] = np.maximum(arr_w, 1e-6)
        mask[i, :nv] = True
        gt[i] = np.median(np.asarray(buckets_gt[k]), axis=0)
    return X, w, mask, gt, scale


def main():
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job2] Starting TUM Hard Regimes on {dev}", flush=True)

    all_results = {}
    csv_rows = []

    for bb_name in ("mast3r", "dust3r", "vggt"):
        print(f"\n[Job2] Loading backbone: {bb_name} ...", flush=True)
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
        regime_pools = {reg: {m: [] for m in METHOD_NAMES} for reg in ("static", "dynamic", "low_texture")}
        regime_raw_c = {reg: [] for reg in ("static", "dynamic", "low_texture")}
        regime_raw_e = {reg: [] for reg in ("static", "dynamic", "low_texture")}

        for seq_name, cam, reg_type, step in SEQUENCES:
            t0 = time.time()
            try:
                imgpaths, gtinfo, intr = load_tum_frames(seq_name, cam, step, nfr=NFR)
                if len(imgpaths) < 6:
                    print(f"  [SKIP] {seq_name}: too few frames", flush=True)
                    continue

                if bb_name in ("mast3r", "dust3r"):
                    images = load_images(imgpaths, size=512, verbose=False)
                    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                    out = inference(pairs, model, dev, batch_size=8, verbose=False)
                    X, w, mask, gt, scale = build_sets_pairwise(out, gtinfo, intr)
                else:
                    images = load_and_preprocess_images(imgpaths).to(dev)
                    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=dtype):
                            pred = model(images)
                    X, w, mask, gt, scale = build_sets_vggt(pred, gtinfo, intr)

                if X is None or len(X) < 10:
                    print(f"  [SKIP] {bb_name} {seq_name}: empty sets", flush=True)
                    continue

                # Raw calibration on valid entries
                raw_e = np.linalg.norm(X - gt[:, None, :], axis=2)[mask]
                raw_c = w[mask]
                cal = confidence_calibration(raw_c, raw_e, thr1=0.25, thr2=0.50)
                regime_raw_c[reg_type].append(raw_c[::4])
                regime_raw_e[reg_type].append(raw_e[::4])

                preds = run_all_methods_batched(X, w, mask, device=dev)
                seq_res = {
                    "regime_type": reg_type,
                    "n_sets": int(len(X)),
                    "scale": float(scale),
                    "calibration": cal,
                    "natural": {},
                }
                for m in METHOD_NAMES:
                    e = np.linalg.norm(preds[m] - gt, axis=1)
                    regime_pools[reg_type][m].append(e)
                    met = compute_metrics(e)
                    seq_res["natural"][m] = met
                    csv_rows.append({
                        "backbone": bb_name, "regime_type": reg_type, "sequence": seq_name,
                        "attack": "natural", "method": m, **met,
                    })

                # Also run adversarial regimes on up to 3000 sets
                for atk in ("realistic_lowconf", "adv_20", "adv_40", "adv_unbounded_1e6"):
                    sub = min(len(X), 3000)
                    Xc, wc = apply_contamination(X[:sub], w[:sub], mask[:sub], regime=atk, seed=7)
                    pc = run_all_methods_batched(Xc, wc, mask[:sub], device=dev)
                    seq_res[atk] = {}
                    for m in METHOD_NAMES:
                        ec = np.linalg.norm(pc[m] - gt[:sub], axis=1)
                        metc = compute_metrics(ec)
                        seq_res[atk][m] = metc
                        csv_rows.append({
                            "backbone": bb_name, "regime_type": reg_type, "sequence": seq_name,
                            "attack": atk, "method": m, **metc,
                        })

                # Save compact cache for key sequences
                if bb_name == "mast3r" and seq_name in (
                    "rgbd_dataset_freiburg3_walking_xyz",
                    "rgbd_dataset_freiburg3_nostructure_notexture_far",
                ):
                    np.savez_compressed(
                        f"{OUT_DIR}/cache_{bb_name}_{seq_name}.npz",
                        X=X[:3000].astype(np.float32),
                        w=w[:3000].astype(np.float32),
                        mask=mask[:3000],
                        gt=gt[:3000].astype(np.float32),
                    )

                all_results[bb_name][seq_name] = seq_res
                print(
                    f"  [{bb_name:6s} {reg_type:11s} {seq_name:45s}] n={len(X)} ({time.time()-t0:.1f}s) | "
                    f"med: cm={seq_res['natural']['coord_median']['median']:.4f} "
                    f"wgm={seq_res['natural']['wgm']['median']:.4f} "
                    f"ftm={seq_res['natural']['ft_mean']['median']:.4f} | "
                    f"p90: cm={seq_res['natural']['coord_median']['p90']:.4f} "
                    f"ftm={seq_res['natural']['ft_mean']['p90']:.4f} | "
                    f"gor25: cm={seq_res['natural']['coord_median']['gor_0.25']:.3f} "
                    f"ftm={seq_res['natural']['ft_mean']['gor_0.25']:.3f}",
                    flush=True,
                )
            except Exception as ex:
                print(f"  [ERROR] {bb_name} {seq_name}: {ex}", flush=True)
                traceback.print_exc()

        # Pooled per-regime summary + statistical significance
        all_results[bb_name]["_POOLED_BY_REGIME_"] = {}
        for reg_type in ("static", "dynamic", "low_texture"):
            if not regime_pools[reg_type]["ft_mean"]:
                continue
            pooled = {m: np.concatenate(regime_pools[reg_type][m]) for m in METHOD_NAMES}
            p_met = {m: compute_metrics(pooled[m]) for m in METHOD_NAMES}
            sig = {
                ours: {
                    base: paired_significance(pooled[ours], pooled[base])
                    for base in ("coord_median", "conf_mean", "wgm", "gwgm_orig")
                }
                for ours in ("ft_mean", "tc_gwgm", "aniso_ft_mean", "core_ft_mean")
            }
            p_cal = confidence_calibration(
                np.concatenate(regime_raw_c[reg_type]),
                np.concatenate(regime_raw_e[reg_type]),
            )
            all_results[bb_name]["_POOLED_BY_REGIME_"][reg_type] = {
                "metrics": p_met,
                "significance": sig,
                "calibration": p_cal,
            }
            for m in METHOD_NAMES:
                csv_rows.append({
                    "backbone": bb_name, "regime_type": reg_type, "sequence": "POOLED",
                    "attack": "natural", "method": m, **p_met[m],
                })

        save_json(f"{OUT_DIR}/results_tum_hard.json", all_results)
        save_summary_csv(f"{OUT_DIR}/summary_tum_hard.csv", csv_rows)
        del model
        torch.cuda.empty_cache()

    print(f"\n[Job2] DONE in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
