import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 3: Real Downstream 3D Reconstruction & Camera Pose Estimation Pipeline (Estimated Poses, NO GT Pose Lifting).
Directly addresses Reviewer 1-d, Reviewer 2-1, and Table VIII (including conf_mean, wgm, coord_median, gwgm_orig, cgm_orig, and upgraded estimators).
Evaluates Accuracy, Completeness, Chamfer, F-score@5cm/10cm, P90/P95, GOR, and downstream Camera ATE RMSE.
"""
import os
import sys
import time
import traceback
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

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
    apply_contamination,
    save_json,
    save_summary_csv,
)

OUT_DIR = f"{RESULTS_ROOT}/job3_downstream_recon"
os.makedirs(OUT_DIR, exist_ok=True)

W0, H0 = 640, 480
FX7 = FY7 = 585.0
CX7, CY7 = 320.0, 240.0
TUM_INTR = {
    "freiburg1": (517.3, 516.5, 318.6, 255.3),
    "freiburg3": (535.4, 539.2, 320.1, 247.6),
}


def umeyama_sim3(src, dst, with_scale=True):
    """Estimate Sim(3) or SE(3) aligning src -> dst: dst ~ s * R @ src + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    S = src - mu_s
    D = dst - mu_d
    cov = (D.T @ S) / max(len(src), 1)
    U, sig, Vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[2] = -1.0
    R = U @ np.diag(d) @ Vt
    if with_scale:
        var_s = np.mean(np.sum(S ** 2, axis=1))
        s = float(np.sum(sig * d) / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def ransac_umeyama(src, dst, n_iter=60, thr=0.15, with_scale=True, seed=0):
    rng = np.random.RandomState(seed)
    n = len(src)
    if n < 4:
        return 1.0, np.eye(3), np.zeros(3)
    best_inl = None
    best_cnt = -1
    for _ in range(n_iter):
        idx = rng.choice(n, 4, replace=False)
        s, R, t = umeyama_sim3(src[idx], dst[idx], with_scale=with_scale)
        if not (0.2 < s < 5.0):
            continue
        pred = s * (src @ R.T) + t[None, :]
        err = np.linalg.norm(pred - dst, axis=1)
        inl = err < thr
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
    if best_inl is not None and best_cnt >= 6:
        return umeyama_sim3(src[best_inl], dst[best_inl], with_scale=with_scale)
    return umeyama_sim3(src, dst, with_scale=with_scale)


def estimate_global_poses_from_pairs(out, n_views):
    """Estimate global camera-to-world Sim(3) poses T_i (anchored at view 0) purely from
    MASt3R/DUSt3R pairwise pointmaps (pred1['pts3d'] and pred2['pts3d_in_other_view'])
    without ANY ground truth poses!
    """
    v1, v2 = out["view1"], out["view2"]
    p1, p2 = out["pred1"], out["pred2"]

    def get(d, k, idx):
        x = d[k][idx]
        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    nP = len(p1["pts3d"]) if isinstance(p1["pts3d"], (list, tuple)) else p1["pts3d"].shape[0]
    pair_map = {}
    for idx in range(nP):
        a = int(get(v1, "idx", idx))
        b = int(get(v2, "idx", idx))
        pair_map[(a, b)] = idx

    # Direct poses relative to view 0: for pair (0, j), p2['pts3d_in_other_view'] is view j in frame 0,
    # while for pair (j, 0), p1['pts3d'] is view j in frame j.
    poses = {0: (1.0, np.eye(3), np.zeros(3))}
    for j in range(1, n_views):
        if (0, j) in pair_map and (j, 0) in pair_map:
            idx_0j = pair_map[(0, j)]
            idx_j0 = pair_map[(j, 0)]
            pts_j_in_0 = get(p2, "pts3d_in_other_view", idx_0j)
            conf_j_in_0 = get(p2, "conf", idx_0j)
            pts_j_in_j = get(p1, "pts3d", idx_j0)
            conf_j_in_j = get(p1, "conf", idx_j0)
            # Subsample high-confidence pixels
            c_comb = np.minimum(conf_j_in_0, conf_j_in_j)
            thr = np.percentile(c_comb, 65)
            ys, xs = np.where(c_comb >= thr)
            if len(ys) > 1000:
                pick = np.random.RandomState(j).choice(len(ys), 1000, replace=False)
                ys, xs = ys[pick], xs[pick]
            src = pts_j_in_j[ys, xs]
            dst = pts_j_in_0[ys, xs]
            s, R, t = ransac_umeyama(src, dst, with_scale=True, seed=j)
            poses[j] = (s, R, t)
        else:
            poses[j] = (1.0, np.eye(3), np.zeros(3))
    return poses, pair_map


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


def load_scene_data(dataset, name, nfr=10):
    if dataset == "7scenes":
        seq_dir = f"{DATA_ROOT}/7scenes/{name}/seq-01"
        stride = 15
        frames = [i * stride for i in range(nfr)]
        imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames]
        gt_depths, gt_poses = [], []
        for fi in frames:
            d = np.array(Image.open(f"{seq_dir}/frame-{fi:06d}.depth.png")).astype(np.float64)
            d[(d <= 0) | (d == 65535)] = 0.0
            gt_depths.append(d / 1000.0)
            gt_poses.append(np.loadtxt(f"{seq_dir}/frame-{fi:06d}.pose.txt"))
        return imgpaths, gt_depths, gt_poses, (FX7, FY7, CX7, CY7)
    else:
        cam = "freiburg1" if "freiburg1" in name else "freiburg3"
        seq_dir = f"{DATA_ROOT}/tum/{name}"
        rgb = read_tum_list(f"{seq_dir}/rgb.txt")
        dep = read_tum_list(f"{seq_dir}/depth.txt")
        gt = read_tum_list(f"{seq_dir}/groundtruth.txt")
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
        step = min(20, max(1, len(trip) // nfr))
        sel = trip[::step][:nfr]
        imgpaths = [f"{seq_dir}/{r}" for r, _, _ in sel]
        gt_depths = [np.array(Image.open(f"{seq_dir}/{d}")).astype(np.float64) / 5000.0 for _, d, _ in sel]
        gt_poses = [quat_to_T(g) for _, _, g in sel]
        return imgpaths, gt_depths, gt_poses, TUM_INTR[cam]


def eval_reconstruction_and_pose(pred_pts_est_world, gt_pts_world, view_ids, cam_pts_per_view, gt_poses):
    """Align reconstructed 3D pointcloud to GT via Sim(3) (standard benchmark protocol) and compute:
      - Direct per-point 3D error (Median, Mean, P90, P95, GOR@0.25m, GOR@0.50m)
      - Surface Reconstruction Metrics via KD-Tree: Accuracy, Completeness, Chamfer, F-score@5cm, F-score@10cm
      - Downstream Camera Pose ATE RMSE (by aligning each view's local camera points to the fused global 3D points)
    """
    # Align global frame using robust RANSAC-Umeyama on predicted vs GT correspondences
    sub = min(len(pred_pts_est_world), 4000)
    idx = np.random.RandomState(0).choice(len(pred_pts_est_world), sub, replace=False)
    s_g, R_g, t_g = ransac_umeyama(pred_pts_est_world[idx], gt_pts_world[idx], n_iter=80, thr=0.20, with_scale=True)
    aligned = s_g * (pred_pts_est_world @ R_g.T) + t_g[None, :]

    pt_errs = np.linalg.norm(aligned - gt_pts_world, axis=1)
    met = compute_metrics(pt_errs, thr1=0.25, thr2=0.50)

    # KD-Tree surface reconstruction metrics (subsample to 8000 points for speed)
    ksub = min(len(aligned), 8000)
    kidx = np.random.RandomState(1).choice(len(aligned), ksub, replace=False)
    P_rec = aligned[kidx]
    P_gt = gt_pts_world[kidx]
    tree_gt = cKDTree(P_gt)
    tree_rec = cKDTree(P_rec)
    acc_d, _ = tree_gt.query(P_rec, k=1)
    comp_d, _ = tree_rec.query(P_gt, k=1)
    acc_mean, comp_mean = float(np.mean(acc_d)), float(np.mean(comp_d))
    chamfer = 0.5 * (acc_mean + comp_mean)
    # F-scores at 5cm and 10cm
    for cm, thr in ((5, 0.05), (10, 0.10)):
        prec = float(np.mean(acc_d < thr))
        rec = float(np.mean(comp_d < thr))
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        met[f"fscore_{cm}cm"] = f1
    met["acc_mean"] = acc_mean
    met["acc_median"] = float(np.median(acc_d))
    met["comp_mean"] = comp_mean
    met["comp_median"] = float(np.median(comp_d))
    met["chamfer"] = chamfer

    # Downstream Camera Pose ATE RMSE: re-estimate each camera's pose from fused global points
    est_centers = []
    gt_centers = []
    for v_id in sorted(np.unique(view_ids)):
        m = view_ids == v_id
        if m.sum() < 15:
            continue
        # Local camera points -> fused global aligned points gives camera-to-world pose
        _, R_v, t_v = umeyama_sim3(cam_pts_per_view[m], aligned[m], with_scale=True)
        est_centers.append(t_v)
        gt_centers.append(gt_poses[int(v_id)][:3, 3])
    if len(est_centers) >= 3:
        est_c = np.asarray(est_centers)
        gt_c = np.asarray(gt_centers)
        # Align camera trajectory via SE(3) (scale already aligned globally)
        _, R_t, t_t = umeyama_sim3(est_c, gt_c, with_scale=False)
        est_c_al = est_c @ R_t.T + t_t[None, :]
        ate = float(np.sqrt(np.mean(np.sum((est_c_al - gt_c) ** 2, axis=1))))
        met["ate_rmse"] = ate
    else:
        met["ate_rmse"] = None
    return met, pt_errs


def main():
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job3] Downstream Estimated-Pose 3D Reconstruction starting on {dev}", flush=True)

    TASKS = [
        ("7scenes", "chess"),
        ("7scenes", "fire"),
        ("7scenes", "heads"),
        ("7scenes", "office"),
        ("7scenes", "pumpkin"),
        ("7scenes", "redkitchen"),
        ("7scenes", "stairs"),
        ("tum", "rgbd_dataset_freiburg1_xyz"),
        ("tum", "rgbd_dataset_freiburg3_walking_xyz"),
    ]

    all_results = {}
    csv_rows = []

    for bb_name in ("mast3r", "dust3r"):
        print(f"\n[Job3] Loading {bb_name} ...", flush=True)
        if bb_name == "mast3r":
            model = AsymmetricMASt3R.from_pretrained(
                f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
            ).to(dev).eval()
        else:
            model = AsymmetricCroCo3DStereo.from_pretrained(
                "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"
            ).to(dev).eval()

        all_results[bb_name] = {}
        pooled_natural = {m: [] for m in METHOD_NAMES}

        for ds, sc in TASKS:
            t0 = time.time()
            try:
                imgpaths, gt_depths, gt_poses, intr = load_scene_data(ds, sc, nfr=10)
                FX, FY, CX, CY = intr
                images = load_images(imgpaths, size=512, verbose=False)
                pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                out = inference(pairs, model, dev, batch_size=8, verbose=False)

                # 1. Estimate global poses WITHOUT ground truth
                est_poses, pair_map = estimate_global_poses_from_pairs(out, len(imgpaths))

                # 2. Build multi-view cross-camera candidate sets in estimated world frame
                p1, p2 = out["pred1"], out["pred2"]
                def get(d, k, idx):
                    x = d[k][idx]
                    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

                X_list, w_list, gt_list, vid_list, cam_list = [], [], [], [], []
                n_views = len(imgpaths)
                for a in range(n_views):
                    s_a, R_a, t_a = est_poses[a]
                    dm = gt_depths[a]
                    P_gt = gt_poses[a]
                    R_gt, t_gt = P_gt[:3, :3], P_gt[:3, 3]
                    # Collect ALL predictions of view a's pixels:
                    # (1) From pairs (a, b): p1['pts3d'] lifted by est_poses[a]
                    # (2) From pairs (b, a): p2['pts3d_in_other_view'] lifted by est_poses[b] (true cross-view!)
                    preds_a = []
                    confs_a = []
                    for b in range(n_views):
                        if b == a:
                            continue
                        if (a, b) in pair_map:
                            idx_ab = pair_map[(a, b)]
                            pt = get(p1, "pts3d", idx_ab)
                            cf = get(p1, "conf", idx_ab)
                            pt_w = s_a * np.einsum("hwj,ij->hwi", pt, R_a) + t_a[None, None, :]
                            preds_a.append(pt_w)
                            confs_a.append(cf)
                        if (b, a) in pair_map:
                            idx_ba = pair_map[(b, a)]
                            s_b, R_b, t_b = est_poses[b]
                            pt2 = get(p2, "pts3d_in_other_view", idx_ba)
                            cf2 = get(p2, "conf", idx_ba)
                            pt2_w = s_b * np.einsum("hwj,ij->hwi", pt2, R_b) + t_b[None, None, :]
                            preds_a.append(pt2_w)
                            confs_a.append(cf2)
                    if len(preds_a) < 6:
                        continue
                    pts_stack = np.stack(preds_a, axis=0)   # [K, Hs, Ws, 3]
                    conf_stack = np.stack(confs_a, axis=0)  # [K, Hs, Ws]
                    K, Hs, Ws, _ = pts_stack.shape
                    sx, sy = W0 / float(Ws), H0 / float(Hs)
                    yy, xx = np.meshgrid(np.arange(0, Hs, 8), np.arange(0, Ws, 8), indexing="ij")
                    yy, xx = yy.ravel(), xx.ravel()
                    uu = np.clip((xx * sx).astype(int), 0, W0 - 1)
                    vv = np.clip((yy * sy).astype(int), 0, H0 - 1)
                    zg = dm[vv, uu]
                    valid = (zg > 0.05) & (zg < 8.0)
                    if not np.any(valid):
                        continue
                    yy, xx, uu, vv, zg = yy[valid], xx[valid], uu[valid], vv[valid], zg[valid]
                    gt_cam = np.stack([(uu - CX) / FX * zg, (vv - CY) / FY * zg, zg], axis=1)
                    gt_w = gt_cam @ R_gt.T + t_gt[None, :]
                    cand_w = pts_stack[:, yy, xx, :].transpose(1, 0, 2)  # [M_v, K, 3]
                    cand_c = conf_stack[:, yy, xx].T                    # [M_v, K]
                    X_list.append(cand_w)
                    w_list.append(cand_c)
                    gt_list.append(gt_w)
                    vid_list.append(np.full(len(gt_w), a, dtype=int))
                    cam_list.append(gt_cam)

                if not X_list:
                    continue
                X = np.concatenate(X_list, axis=0)
                w = np.concatenate(w_list, axis=0)
                gt = np.concatenate(gt_list, axis=0)
                vids = np.concatenate(vid_list, axis=0)
                cams = np.concatenate(cam_list, axis=0)
                if len(X) > 10000:
                    pick = np.random.RandomState(42).choice(len(X), 10000, replace=False)
                    X, w, gt, vids, cams = X[pick], w[pick], gt[pick], vids[pick], cams[pick]
                mask = np.ones(w.shape, dtype=bool)

                sc_res = {"n_sets": int(len(X)), "n_cand": int(X.shape[1]), "natural": {}}
                preds = run_all_methods_batched(X, w, mask, device=dev)
                for m in METHOD_NAMES:
                    met, pt_e = eval_reconstruction_and_pose(preds[m], gt, vids, cams, gt_poses)
                    sc_res["natural"][m] = met
                    pooled_natural[m].append(pt_e)
                    csv_rows.append({
                        "backbone": bb_name, "dataset": ds, "scene": sc,
                        "attack": "natural", "method": m, **met,
                    })

                # Adversarial stress tests on estimated-pose downstream pipeline
                for atk in ("adv_20", "adv_unbounded_1e6"):
                    sub = min(len(X), 4000)
                    Xc, wc = apply_contamination(X[:sub], w[:sub], mask[:sub], regime=atk, seed=11)
                    pc = run_all_methods_batched(Xc, wc, mask[:sub], device=dev)
                    sc_res[atk] = {}
                    for m in METHOD_NAMES:
                        metc, _ = eval_reconstruction_and_pose(pc[m], gt[:sub], vids[:sub], cams[:sub], gt_poses)
                        sc_res[atk][m] = metc
                        csv_rows.append({
                            "backbone": bb_name, "dataset": ds, "scene": sc,
                            "attack": atk, "method": m, **metc,
                        })

                all_results[bb_name][f"{ds}_{sc}"] = sc_res
                print(
                    f"  [{bb_name:6s} {ds:7s} {sc:35s}] ({time.time()-t0:.1f}s) | "
                    f"Chamfer: mean={sc_res['natural']['conf_mean']['chamfer']:.4f} "
                    f"cm={sc_res['natural']['coord_median']['chamfer']:.4f} "
                    f"ftm={sc_res['natural']['ft_mean']['chamfer']:.4f} "
                    f"tc={sc_res['natural']['tc_gwgm']['chamfer']:.4f} | "
                    f"F10: cm={sc_res['natural']['coord_median']['fscore_10cm']:.3f} "
                    f"ftm={sc_res['natural']['ft_mean']['fscore_10cm']:.3f}",
                    flush=True,
                )
            except Exception as ex:
                print(f"  [ERROR] {bb_name} {ds} {sc}: {ex}", flush=True)
                traceback.print_exc()

            save_json(f"{OUT_DIR}/results_downstream_recon.json", all_results)
            save_summary_csv(f"{OUT_DIR}/summary_downstream_recon.csv", csv_rows)

        if pooled_natural["ft_mean"]:
            pooled = {m: np.concatenate(pooled_natural[m]) for m in METHOD_NAMES}
            all_results[bb_name]["_POOLED_NATURAL_"] = {
                "metrics": {m: compute_metrics(pooled[m]) for m in METHOD_NAMES},
                "significance": {
                    ours: {
                        base: paired_significance(pooled[ours], pooled[base])
                        for base in ("coord_median", "conf_mean", "wgm", "gwgm_orig")
                    }
                    for ours in ("ft_mean", "tc_gwgm", "aniso_ft_mean", "core_ft_mean")
                },
            }
            save_json(f"{OUT_DIR}/results_downstream_recon.json", all_results)

        del model
        torch.cuda.empty_cache()

    print(f"\n[Job3] DONE in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
