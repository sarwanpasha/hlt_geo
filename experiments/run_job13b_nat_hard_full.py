import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 13B: Comprehensive Pillar 1 Test Benchmark
1. Natural Hard-Regime Pointmap Aggregation (Wide-Baseline stride 20/40/60, Low-Texture, Dynamic)
   with tail metrics (P90, P95, P99, GOR@10cm, GOR@25cm, GOR@5%depth, AbsRel),
   GT Static vs Dynamic/Occluded stratification, and Observable Difficulty Stratification.
2. Full Downstream Estimated-Pose 3D Reconstruction (Chamfer, F@5cm, F@10cm, ATE, P90, P95, GOR@10cm)
   on 12 Hard Natural Test Scenes for MASt3R, DUSt3R, and VGGT-1B (world_points & depth+camera).
3. Full Compiled Speed Benchmark (512x384, N=5/10/20).
Strictly disjoint from Job 13A held-out validation split!
"""
import os
import sys
import time
import traceback
import numpy as np
import torch
from PIL import Image
from scipy.stats import wilcoxon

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
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

from experiments import run_job1_7scenes_wb as J1
from experiments import run_job2_tum_hard as J2
from experiments import run_job3_downstream_recon as J3
from experiments import run_job7_aniso_mcd_real as J7
from hltgeo import round2_common as RC
from hltgeo import fast_aniso as FA
from hltgeo import fast_skip_aniso as FSA
from hltgeo.exp_common import run_all_methods_batched, apply_contamination, save_json, save_summary_csv
from experiments.run_job13a_val_speed_vggt import ext_metrics, umeyama_sim3, bench_gpu
from experiments.run_job13a2 import tum_pose_to_mat, load_val_scene_fixed

OUT_DIR = f"{RESULTS_ROOT}/job13"
os.makedirs(OUT_DIR, exist_ok=True)
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

BASELINES = [
    "coord_median", "conf_mean", "wgm", "unweighted_gm",
    "huber", "ransac", "gwgm_orig", "cgm_orig", "tc_gwgm", "core_ft_mean",
]
OURS_CONFIGS = {
    "aniso_mcd_tukey_wgm": dict(tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1, adaptive_ridge=False, w_power=1.0, it_m0=40, it_core=25, it_est=40, skip_tau=0.0),
    "aniso_mcd_ft_wgm":    dict(tau1=1.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1, adaptive_ridge=False, w_power=1.0, it_m0=40, it_core=25, it_est=40, skip_tau=0.0),
    "fast_skip_aniso_mean": dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", ridge=0.15, adaptive_ridge=True, w_power=1.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0),
    "fast_skip_aniso_wgm":  dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm",  ridge=0.15, adaptive_ridge=True, w_power=1.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0),
    "geom_aniso_mean":      dict(tau1=1.0, tau2=3.5, cap=2.0, fusion="mean", ridge=0.15, adaptive_ridge=True, w_power=0.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0),
}
ALL_METHODS = BASELINES + list(OURS_CONFIGS.keys())


def run_all_methods_13b(X_np, w_np, mask_np, dev):
    out = {}
    base_res = run_all_methods_batched(X_np, w_np, mask_np, device=str(dev), chunk=4096)
    for m in BASELINES:
        out[m] = base_res[m]
    Xt = torch.tensor(X_np, device=dev, dtype=torch.float32)
    wt = torch.tensor(w_np, device=dev, dtype=torch.float32)
    mt = torch.tensor(mask_np, device=dev, dtype=torch.bool)
    with torch.no_grad():
        for name, kw in OURS_CONFIGS.items():
            out[name] = FSA.fast_skip_aniso_mcd(Xt, wt, mt, **kw).cpu().numpy().astype(np.float64)
    return out


def compute_gt_dynamic_mask(gt_w, vids, gt_depths, gt_poses, intr, depth_tol=0.15, min_disagree_frac=0.25):
    """Label each 3D GT point as dynamic/occluded (True) vs static (False) by warping
    into all other views using GT poses & intrinsics and checking GT depth agreement."""
    FX, FY, CX, CY = intr
    S = len(gt_depths)
    H, W = gt_depths[0].shape
    M = len(gt_w)
    vis_cnt = np.zeros(M, dtype=np.int32)
    dis_cnt = np.zeros(M, dtype=np.int32)
    for b in range(S):
        P_inv = np.linalg.inv(gt_poses[b])
        Rb, tb = P_inv[:3, :3], P_inv[:3, 3]
        Pc = gt_w @ Rb.T + tb[None, :]
        z = Pc[:, 2]
        ok = (z > 0.1) & (vids != b)
        zs = np.where(ok, z, 1.0)
        u = np.round(FX * Pc[:, 0] / zs + CX).astype(int)
        v = np.round(FY * Pc[:, 1] / zs + CY).astype(int)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ui = np.clip(u, 0, W - 1)
        vi = np.clip(v, 0, H - 1)
        db = gt_depths[b][vi, ui]
        ok &= (db > 0.1) & (db < 8.0)
        vis_cnt += ok.astype(np.int32)
        dis_cnt += (ok & (np.abs(db - z) > depth_tol)).astype(np.int32)
    frac = dis_cnt / np.maximum(vis_cnt, 1)
    return (vis_cnt >= 2) & (frac >= min_disagree_frac)


def build_pairwise_full(model, dev, imgpaths, gt_depths, gt_poses, intr):
    images = load_images(imgpaths, size=512, verbose=False)
    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
    out = inference(pairs, model, dev, batch_size=8, verbose=False)
    built = J7.build_downstream_sets(out, imgpaths, gt_depths, gt_poses, intr)
    if built is None:
        return None
    X, w, gt, vids, cams = built
    mask = np.ones(w.shape, dtype=bool)
    depths = np.linalg.norm(cams, axis=1)
    # Aligned copy for pointmap metrics (raw X kept for downstream J3.eval_reconstruction_and_pose)
    m0 = np.median(X, axis=1)
    s_al, R_al, t_al = umeyama_sim3(m0, gt)
    r0 = np.linalg.norm(s_al * (m0 @ R_al.T) + t_al - gt, axis=1)
    inl = r0 <= np.percentile(r0, 75)
    if inl.sum() >= 20:
        s_al, R_al, t_al = umeyama_sim3(m0[inl], gt[inl])
    X_al = s_al * np.einsum("mni,ji->mnj", X, R_al) + t_al[None, None, :]
    return X, X_al, w, mask, gt, vids, cams, depths


def build_vggt_full(model, dev, imgpaths, gt_depths, gt_poses, intr, head="world_points", rel_depth_tol=None, grid_step=8, min_cand=3):
    FX, FY, CX, CY = intr
    images = load_and_preprocess_images(imgpaths).to(dev)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            pred = model(images)
    ext_t, K_t = pose_encoding_to_extri_intri(pred["pose_enc"].float(), images.shape[-2:])
    ext = ext_t[0].detach().float().cpu().numpy() if ext_t.ndim == 4 else ext_t.detach().float().cpu().numpy()
    K = K_t[0].detach().float().cpu().numpy() if K_t.ndim == 4 else K_t.detach().float().cpu().numpy()
    dep = pred["depth"].detach().float().cpu().numpy()
    if dep.ndim == 5: dep = dep[0]
    dep_2d = dep[..., 0] if dep.shape[-1] == 1 else dep

    if head == "world_points":
        wp = pred["world_points"].detach().float().cpu().numpy()
        wc = pred["world_points_conf"].detach().float().cpu().numpy()
        if wp.ndim == 5: wp = wp[0]
        if wc.ndim == 4: wc = wc[0]
    else:
        wp = unproject_depth_map_to_point_map(dep_2d[..., None], ext, K)
        wc = pred["depth_conf"].detach().float().cpu().numpy()
        if wc.ndim == 4: wc = wc[0]

    S, Hd, Wd, _ = wp.shape
    sx, sy = 640.0 / float(Wd), 480.0 / float(Hd)
    X_list, w_list, m_list, gt_list, vid_list, cam_list = [], [], [], [], [], []
    for a in range(S):
        dm = gt_depths[a]
        P_gt = gt_poses[a]
        R_gt, t_gt = P_gt[:3, :3], P_gt[:3, 3]
        yy, xx = np.meshgrid(np.arange(0, Hd, grid_step), np.arange(0, Wd, grid_step), indexing="ij")
        yy, xx = yy.ravel(), xx.ravel()
        uu = np.clip((xx * sx).astype(int), 0, 639)
        vv = np.clip((yy * sy).astype(int), 0, 479)
        zg = dm[vv, uu]
        valid = (zg > 0.05) & (zg < 8.0) & np.isfinite(zg)
        if not np.any(valid): continue
        yy, xx, uu, vv, zg = yy[valid], xx[valid], uu[valid], vv[valid], zg[valid]
        gt_cam = np.stack([(uu - CX) / FX * zg, (vv - CY) / FY * zg, zg], axis=1)
        gt_w = gt_cam @ R_gt.T + t_gt[None, :]
        M = len(yy)
        Pa = wp[a, yy, xx]
        cand_x, cand_w, cand_m = [Pa], [wc[a, yy, xx]], [np.ones(M, dtype=bool)]
        for b in range(S):
            if b == a: continue
            Rb, tb = ext[b, :3, :3], ext[b, :3, 3]
            Pc = Pa @ Rb.T + tb[None, :]
            z = Pc[:, 2]
            ok = z > 1e-4
            zs = np.where(ok, z, 1.0)
            px = K[b, 0, 0] * Pc[:, 0] / zs + K[b, 0, 2]
            py = K[b, 1, 1] * Pc[:, 1] / zs + K[b, 1, 2]
            ok &= (px >= 0) & (px <= Wd - 1) & (py >= 0) & (py <= Hd - 1)
            pxi = np.clip(np.round(px).astype(int), 0, Wd - 1)
            pyi = np.clip(np.round(py).astype(int), 0, Hd - 1)
            if rel_depth_tol is not None:
                db = dep_2d[b, pyi, pxi]
                ok &= np.abs(db - z) <= rel_depth_tol * np.maximum(z, 1e-6)
            cand_x.append(wp[b, pyi, pxi])
            cand_w.append(wc[b, pyi, pxi])
            cand_m.append(ok)
        Xs = np.stack(cand_x, axis=1)
        ws = np.stack(cand_w, axis=1)
        ms = np.stack(cand_m, axis=1)
        keep = ms.sum(axis=1) >= min_cand
        if not np.any(keep): continue
        X_list.append(Xs[keep])
        w_list.append(np.maximum(ws[keep], 1e-6))
        m_list.append(ms[keep])
        gt_list.append(gt_w[keep])
        vid_list.append(np.full(int(keep.sum()), a, dtype=int))
        cam_list.append(gt_cam[keep])
    if not X_list: return None
    X = np.concatenate(X_list, axis=0)
    w = np.concatenate(w_list, axis=0)
    mask = np.concatenate(m_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    vids = np.concatenate(vid_list, axis=0)
    cams = np.concatenate(cam_list, axis=0)
    if len(X) > 10000:
        pick = np.random.RandomState(42).choice(len(X), 10000, replace=False)
        X, w, mask, gt, vids, cams = X[pick], w[pick], mask[pick], gt[pick], vids[pick], cams[pick]
    depths = np.linalg.norm(cams, axis=1)
    # Aligned copy for pointmap metrics
    Xt = torch.tensor(X, dtype=torch.float32)
    mt = torch.tensor(mask, dtype=torch.bool)
    m0 = FSA._coord_median(Xt, mt).numpy()
    s_al, R_al, t_al = umeyama_sim3(m0, gt)
    r0 = np.linalg.norm(s_al * (m0 @ R_al.T) + t_al - gt, axis=1)
    inl = r0 <= np.percentile(r0, 75)
    if inl.sum() >= 20:
        s_al, R_al, t_al = umeyama_sim3(m0[inl], gt[inl])
    X_al = s_al * np.einsum("mni,ji->mnj", X, R_al) + t_al[None, None, :]
    return X, X_al, w, mask, gt, vids, cams, depths


def eval_strata(preds, X_al, mask, gt, depths, dyn_mask=None):
    """Evaluate all methods on: all, conflict (r_max/s > 3.0), easy (<= 3.0),
    q4_hard (top 25% spread s), and (if dynamic) gt_static vs gt_dynamic."""
    Xt = torch.tensor(X_al, dtype=torch.float32)
    mt = torch.tensor(mask, dtype=torch.bool)
    mc = FSA._coord_median(Xt, mt)
    rc = torch.linalg.norm(Xt - mc[:, None, :], dim=2)
    sc = RC._nanmed(rc, mt).clamp_min(1e-12)
    rmax = torch.where(mt, rc, torch.zeros_like(rc)).max(dim=1).values
    conflict = (rmax > 3.0 * sc).numpy()
    s_np = sc.numpy()
    q4 = s_np >= np.percentile(s_np, 75)

    strata_masks = {
        "all": np.ones(len(gt), dtype=bool),
        "conflict": conflict,
        "easy": ~conflict,
        "q4_hard": q4,
    }
    if dyn_mask is not None and dyn_mask.sum() >= 50 and (~dyn_mask).sum() >= 50:
        strata_masks["gt_dynamic"] = dyn_mask
        strata_masks["gt_static"] = ~dyn_mask

    res = {"_strata_counts": {k: int(v.sum()) for k, v in strata_masks.items()}}
    for sname, sm in strata_masks.items():
        if sm.sum() < 30:
            continue
        res[sname] = {}
        for m, pred in preds.items():
            res[sname][m] = ext_metrics(pred[sm], gt[sm], depths[sm])
    return res


def eval_downstream(preds_raw, gt, vids, cams, gt_poses):
    res = {}
    for m, pred in preds_raw.items():
        met, pt_e = J3.eval_reconstruction_and_pose(pred, gt, vids, cams, gt_poses)
        pe = pt_e[np.isfinite(pt_e)]
        if len(pe):
            met["p95"] = float(np.percentile(pe, 95))
            met["p99"] = float(np.percentile(pe, 99))
            met["gor_10cm"] = float(np.mean(pe > 0.10))
            met["gor_25cm"] = float(np.mean(pe > 0.25))
        res[m] = met
    return res


def run_full_speed_table(dev):
    print("\n=== PART 3: FULL COMPILED SPEED TABLE (512x384, GH200) ===", flush=True)
    M = 512 * 384
    rows = []
    rng = torch.Generator(device=dev)
    rng.manual_seed(42)

    for N in (5, 10, 20):
        # Compile per-N static-shape functions
        comp_full_m = torch.compile(
            lambda X, w: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean",
                                                 ridge=0.15, adaptive_ridge=True, it_m0=8, it_core=4, it_est=10, skip_tau=0.0),
            mode="reduce-overhead"
        )
        comp_full_w = torch.compile(
            lambda X, w: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm",
                                                 ridge=0.15, adaptive_ridge=True, it_m0=8, it_core=4, it_est=10, skip_tau=0.0),
            mode="reduce-overhead"
        )
        comp_core = torch.compile(FSA._aniso_mcd_core, mode="reduce-overhead")

        def make_comp_skip(fusion):
            def _fn(X, w):
                B, N_, _ = X.shape
                m_c = FSA._coord_median(X, None)
                rc = torch.linalg.norm(X - m_c[:, None, :], dim=2)
                ones_m = torch.ones((B, N_), dtype=torch.bool, device=X.device)
                sc = RC._nanmed(rc, ones_m).clamp_min(1e-12)
                act = rc.max(dim=1).values > (3.0 * sc)
                wmed = RC._nanmed(w, ones_m)
                wbar = torch.minimum(w, 4.0 * wmed[:, None])
                if fusion == "mean":
                    est = (wbar[..., None] * X).sum(dim=1) / wbar.sum(dim=1, keepdim=True).clamp_min(1e-12)
                else:
                    est = FSA._fast_wgm(X, wbar, ones_m, m_c, it=5)
                idx = torch.nonzero(act, as_tuple=False).squeeze(1)
                if idx.numel() > 0:
                    est[idx] = comp_core(X[idx], w[idx], None, m_c[idx], 1.0, 3.5, 4.0, fusion, 0.15, True, 1.0, 8, 4, 10)
                return est
            return _fn

        comp_skip_m = make_comp_skip("mean")
        comp_skip_w = make_comp_skip("wgm")

        for p_act in ((0.15, 0.30, 0.50, 1.0) if N == 10 else (0.25,)):
            X = torch.randn((M, N, 3), device=dev, dtype=torch.float32, generator=rng) * 0.02
            w = torch.rand((M, N), device=dev, dtype=torch.float32, generator=rng) * 4.0 + 1.0
            n_out = int(M * p_act)
            if n_out > 0:
                X[:n_out, 0, :] += 0.5
                if N >= 5: X[:n_out, 1, :] += 0.4
            cmed_ms = None
            j12_ms = None
            for name, fn in [
                ("coord_median", lambda: FSA._coord_median(X, None)),
                ("job12_aniso_wgm", lambda: FA.strict_core_aniso_diag_fast(X, w, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm")["est"]),
                ("job12_aniso_mean", lambda: FA.strict_core_aniso_diag_fast(X, w, tau1=0.0, tau2=3.5, cap=2.0, fusion="mean")["est"]),
                ("compiled_full_mean", lambda: comp_full_m(X, w)),
                ("compiled_full_wgm", lambda: comp_full_w(X, w)),
                ("compiled_skip30_mean", lambda: comp_skip_m(X, w)),
                ("compiled_skip30_wgm", lambda: comp_skip_w(X, w)),
            ]:
                try:
                    med_ms, p90_ms, mem_mb = bench_gpu(fn, n_warm=5, n_rep=20)
                    if name == "coord_median": cmed_ms = med_ms
                    if name == "job12_aniso_wgm": j12_ms = med_ms
                    row = {
                        "M": M, "N": N, "p_act": p_act, "method": name,
                        "median_ms": round(med_ms, 3), "p90_ms": round(p90_ms, 3),
                        "fps": round(1000.0 / med_ms, 1),
                        "vs_cmed": round(med_ms / cmed_ms, 2) if cmed_ms else None,
                        "speedup_vs_j12wgm": round(j12_ms / med_ms, 2) if j12_ms else None,
                        "mem_mb": round(mem_mb, 1),
                    }
                    rows.append(row)
                    print(f"  N={N:2d} p_act={p_act:.2f} | {name:22s}: {med_ms:6.2f} ms ({row['fps']:6.1f} fps) | vs_cmed={row['vs_cmed']}x | vs_j12={row['speedup_vs_j12wgm']}x", flush=True)
                except Exception as ex:
                    print(f"  [ERR speed N={N} {name}]: {ex}", flush=True)
    save_summary_csv(f"{OUT_DIR}/results_job13_speed.csv", rows)
    return rows


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    # Strictly disjoint TEST scenes (zero overlap with Job 13A val: 7-Scenes seq-02, freiburg2_xyz, walking_static[:300])
    TEST_TASKS = []
    # Wide-baseline 7-Scenes seq-01: stride 20, 40, 60 (downstream runs on stride 40!)
    for sc in J1.SCENES:
        for st in (20, 40, 60):
            TEST_TASKS.append(("wide_baseline", f"7scenes_{sc}_s{st}", "7scenes", sc, dict(stride=st, nfr=10, seq="seq-01"), st == 40))
    # Dynamic TUM (strictly disjoint from val!)
    TEST_TASKS.append(("dynamic", "tum_walking_xyz", "tum", "rgbd_dataset_freiburg3_walking_xyz", dict(nfr=10, start_idx=0, end_idx=None), True))
    TEST_TASKS.append(("dynamic", "tum_walking_halfsphere", "tum", "rgbd_dataset_freiburg3_walking_halfsphere", dict(nfr=10, start_idx=0, end_idx=None), True))
    TEST_TASKS.append(("dynamic", "tum_walking_static_test", "tum", "rgbd_dataset_freiburg3_walking_static", dict(nfr=10, start_idx=400, end_idx=None), True))
    # Low-texture TUM
    TEST_TASKS.append(("low_texture", "tum_nostruct_notex_far", "tum", "rgbd_dataset_freiburg3_nostructure_notexture_far", dict(nfr=10, start_idx=0, end_idx=None), True))
    TEST_TASKS.append(("low_texture", "tum_struct_notex_far", "tum", "rgbd_dataset_freiburg3_structure_notexture_far", dict(nfr=10, start_idx=0, end_idx=None), True))
    # Static indoor TUM (extra reference)
    TEST_TASKS.append(("static_indoor", "tum_freiburg1_xyz", "tum", "rgbd_dataset_freiburg1_xyz", dict(nfr=10, start_idx=0, end_idx=None), False))
    TEST_TASKS.append(("static_indoor", "tum_long_office", "tum", "rgbd_dataset_freiburg3_long_office_household", dict(nfr=10, start_idx=0, end_idx=None), False))

    ALL = {"pointmap": {}, "downstream": {}, "adv40_sanity": {}, "speed": []}
    PM_ROWS, DS_ROWS = [], []

    def flush():
        save_json(f"{OUT_DIR}/summary_job13b_full.json", ALL)
        save_summary_csv(f"{OUT_DIR}/results_job13b_pointmap.csv", PM_ROWS)
        save_summary_csv(f"{OUT_DIR}/results_job13b_downstream.csv", DS_ROWS)

    # Pre-run speed table first while GPU is fresh
    ALL["speed"] = run_full_speed_table(dev)
    flush()

    BACKBONE_SPECS = [
        ("mast3r", "pairwise", None),
        ("dust3r", "pairwise", None),
        ("vggt_wp", "vggt", "world_points"),
        ("vggt_dep", "vggt", "depth"),
    ]

    for bb_key, bb_kind, vggt_head in BACKBONE_SPECS:
        print(f"\n==================== BACKBONE: {bb_key} ====================", flush=True)
        if bb_key == "mast3r":
            model = AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval()
        elif bb_key == "dust3r":
            model = AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()
        else:
            model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()

        ALL["pointmap"][bb_key] = {}
        ALL["downstream"][bb_key] = {}
        ALL["adv40_sanity"][bb_key] = {}

        for regime, tag, kind, name, kw, do_ds in TEST_TASKS:
            t0 = time.time()
            try:
                imgpaths, gt_depths, gt_poses, intr = load_val_scene_fixed(kind, name, **kw)
                if len(imgpaths) < 5:
                    continue
                if bb_kind == "pairwise":
                    built = build_pairwise_full(model, dev, imgpaths, gt_depths, gt_poses, intr)
                else:
                    built = build_vggt_full(model, dev, imgpaths, gt_depths, gt_poses, intr, head=vggt_head, rel_depth_tol=None)
                if built is None:
                    continue
                X_raw, X_al, w, mask, gt, vids, cams, depths = built
                dyn_mask = compute_gt_dynamic_mask(gt, vids, gt_depths, gt_poses, intr) if regime == "dynamic" else None

                # Pointmap aggregation on aligned coordinates
                preds_al = run_all_methods_13b(X_al, w, mask, dev)
                strata_res = eval_strata(preds_al, X_al, mask, gt, depths, dyn_mask=dyn_mask)
                ALL["pointmap"][bb_key][tag] = {"regime": regime, **strata_res}

                for sname, smap in strata_res.items():
                    if sname.startswith("_"): continue
                    for m, met in smap.items():
                        PM_ROWS.append({"backbone": bb_key, "regime": regime, "scene": tag, "stratum": sname, "method": m, **met})

                # Downstream estimated-pose reconstruction on hard natural scenes
                ds_str = ""
                if do_ds:
                    preds_raw = run_all_methods_13b(X_raw, w, mask, dev)
                    ds_res = eval_downstream(preds_raw, gt, vids, cams, gt_poses)
                    ALL["downstream"][bb_key][tag] = {"regime": regime, **ds_res}
                    for m, met in ds_res.items():
                        DS_ROWS.append({"backbone": bb_key, "regime": regime, "scene": tag, "method": m, **met})
                    cm_ch = ds_res["coord_median"]["chamfer"] * 100
                    fs_ch = ds_res["fast_skip_aniso_mean"]["chamfer"] * 100
                    gm_ch = ds_res["geom_aniso_mean"]["chamfer"] * 100
                    ds_str = f" | DS Ch: cmed={cm_ch:.2f} skip_m={fs_ch:.2f} geom={gm_ch:.2f}"

                    # adv_40 sanity check on first 2000 sets
                    n_adv = min(2000, len(X_al))
                    Xc, wc = apply_contamination(X_al[:n_adv], w[:n_adv], mask[:n_adv], regime="adv_40", seed=13)
                    Xt = torch.tensor(Xc, device=dev, dtype=torch.float32)
                    wt = torch.tensor(wc, device=dev, dtype=torch.float32)
                    mt = torch.tensor(mask[:n_adv], device=dev, dtype=torch.bool)
                    with torch.no_grad():
                        adv_res = {
                            "coord_median": ext_metrics(FSA._coord_median(Xt, mt).cpu().numpy(), gt[:n_adv]),
                            "fast_skip_aniso_mean": ext_metrics(FSA.fast_skip_aniso_mcd(Xt, wt, mt, **OURS_CONFIGS["fast_skip_aniso_mean"]).cpu().numpy(), gt[:n_adv]),
                            "geom_aniso_mean": ext_metrics(FSA.fast_skip_aniso_mcd(Xt, wt, mt, **OURS_CONFIGS["geom_aniso_mean"]).cpu().numpy(), gt[:n_adv]),
                            "aniso_mcd_tukey_wgm": ext_metrics(FSA.fast_skip_aniso_mcd(Xt, wt, mt, **OURS_CONFIGS["aniso_mcd_tukey_wgm"]).cpu().numpy(), gt[:n_adv]),
                        }
                    ALL["adv40_sanity"][bb_key][tag] = adv_res

                a = strata_res["all"]
                print(f"  [{bb_key:8s} {tag:26s}] ({time.time()-t0:4.1f}s) "
                      f"med: cmed={a['coord_median']['median']*100:5.2f} wgm={a['wgm']['median']*100:5.2f} "
                      f"orig={a['aniso_mcd_tukey_wgm']['median']*100:5.2f} skip_m={a['fast_skip_aniso_mean']['median']*100:5.2f} geom={a['geom_aniso_mean']['median']*100:5.2f} | "
                      f"p90: cmed={a['coord_median']['p90']*100:5.1f} skip_m={a['fast_skip_aniso_mean']['p90']*100:5.1f} geom={a['geom_aniso_mean']['p90']*100:5.1f}{ds_str}", flush=True)
            except Exception as ex:
                print(f"  [ERR {bb_key} {tag}]: {ex}", flush=True)
                traceback.print_exc()

        del model
        torch.cuda.empty_cache()
        flush()

    print(f"\n=== DONE JOB 13B in {(time.time()-t_start)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
