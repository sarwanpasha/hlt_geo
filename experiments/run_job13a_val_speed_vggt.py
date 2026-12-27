import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 13A: Held-out Validation Tuning + VGGT Deep Diagnosis + Fast Agreement-Gated Speed Benchmark.
Strictly held-out validation split (7-Scenes seq-02 + TUM freiburg2_xyz + freiburg3_walking_static[:300]).
Zero overlap with Job 13B test scenes/sequences!
"""
import os
import sys
import time
import json
import traceback
import numpy as np
import torch
from scipy.stats import spearmanr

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
from hltgeo import round2_common as RC
from hltgeo import fast_aniso as FA
from hltgeo import fast_skip_aniso as FSA
from hltgeo.exp_common import (
    batched_coord_median, batched_wgeomedian, batched_conf_mean,
    compute_metrics, apply_contamination, save_json, save_summary_csv
)

OUT_DIR = f"{RESULTS_ROOT}/job13"
os.makedirs(OUT_DIR, exist_ok=True)
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"


def ext_metrics(pred, gt, depths=None):
    e = np.linalg.norm(pred - gt, axis=1)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {}
    m = {
        "n": int(len(e)),
        "median": float(np.median(e)),
        "mean": float(np.mean(e)),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "p90": float(np.percentile(e, 90)),
        "p95": float(np.percentile(e, 95)),
        "p99": float(np.percentile(e, 99)),
        "gor_10cm": float(np.mean(e > 0.10)),
        "gor_25cm": float(np.mean(e > 0.25)),
        "gor_50cm": float(np.mean(e > 0.50)),
    }
    if depths is not None:
        d = depths[np.isfinite(np.linalg.norm(pred - gt, axis=1))]
        d = np.maximum(d, 1e-3)
        rel = e / d
        m["absrel"] = float(np.mean(rel))
        m["gor_5pct"] = float(np.mean(rel > 0.05))
    return m


# ==============================================================================
# PART 1: SPEED & CORRECTNESS BENCHMARK (512x384 = 196,608 pixels on GH200)
# ==============================================================================
def bench_gpu(fn, n_warm=5, n_rep=20):
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    times = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return float(np.median(times)), float(np.percentile(times, 90)), float(mem_mb)


def run_speed_bench(dev):
    print("\n=== PART 1: SPEED BENCHMARK (GH200, 512x384 = 196,608 px) ===", flush=True)
    M = 512 * 384
    results = []
    rng = torch.Generator(device=dev)
    rng.manual_seed(42)

    for N in (5, 10, 20):
        # Generate realistic natural data with controlled active/conflict fraction
        for p_act in (0.15, 0.30, 0.50, 1.0):
            if N != 10 and p_act not in (0.20, 0.30):
                if p_act != 0.30:
                    continue
            X = torch.randn((M, N, 3), device=dev, dtype=torch.float32, generator=rng) * 0.02
            w = torch.rand((M, N), device=dev, dtype=torch.float32, generator=rng) * 4.0 + 1.0
            # Inject natural-like outliers into p_act fraction of pixels (1-3 outlier views)
            n_out_px = int(M * p_act)
            if n_out_px > 0:
                X[:n_out_px, 0, :] += 0.5
                if N >= 5:
                    X[:n_out_px, 1, :] += 0.4

            # Measure actual active fraction
            _, emp_act = FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", skip_tau=3.0, return_active_frac=True)

            configs = [
                ("coord_median", lambda: FSA._coord_median(X, None)),
                ("job12_aniso_wgm", lambda: FA.strict_core_aniso_diag_fast(X, w, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm")["est"]),
                ("job12_aniso_mean", lambda: FA.strict_core_aniso_diag_fast(X, w, tau1=0.0, tau2=3.5, cap=2.0, fusion="mean")["est"]),
                ("fast_warm_wgm", lambda: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", skip_tau=0.0)),
                ("fast_warm_mean", lambda: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", skip_tau=0.0)),
                ("fast_skip30_wgm", lambda: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", skip_tau=3.0)),
                ("fast_skip30_mean", lambda: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", skip_tau=3.0)),
                ("fast_skip25_mean", lambda: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", skip_tau=2.5)),
            ]
            cmed_ms = None
            j12_wgm_ms = None
            for name, fn in configs:
                med_ms, p90_ms, mem_mb = bench_gpu(fn, n_warm=3, n_rep=12)
                if name == "coord_median":
                    cmed_ms = med_ms
                if name == "job12_aniso_wgm":
                    j12_wgm_ms = med_ms
                row = {
                    "M": M, "N": N, "p_act_target": p_act, "emp_act_frac": round(emp_act, 4),
                    "method": name, "median_ms": round(med_ms, 3), "p90_ms": round(p90_ms, 3),
                    "fps": round(1000.0 / med_ms, 1),
                    "vs_cmed": round(med_ms / cmed_ms, 2) if cmed_ms else None,
                    "speedup_vs_j12wgm": round(j12_wgm_ms / med_ms, 2) if j12_wgm_ms else None,
                    "mem_mb": round(mem_mb, 1),
                }
                results.append(row)
                print(f"  N={N:2d} p_act={p_act:.2f} (emp={emp_act:.2f}) | {name:18s}: {med_ms:6.2f} ms ({1000/med_ms:5.1f} fps) | vs_cmed={row['vs_cmed']}x | mem={mem_mb:.0f}MB", flush=True)

    # Also test breakdown correctness of fast_skip30 vs full job12 on adv_40 and adv_1e6
    X_np = np.random.RandomState(0).randn(2000, 10, 3) * 0.05
    w_np = np.random.RandomState(0).rand(2000, 10) * 4.0 + 1.0
    m_np = np.ones((2000, 10), dtype=bool)
    gt_np = np.zeros((2000, 3))
    bk_check = {}
    for reg in ("clean", "adv_40", "adv_unbounded_1e6"):
        if reg == "clean":
            Xr, wr = X_np, w_np
        else:
            Xr, wr = apply_contamination(X_np, w_np, m_np, regime=reg, seed=7)
        Xt = torch.tensor(Xr, device=dev, dtype=torch.float32)
        wt = torch.tensor(wr, device=dev, dtype=torch.float32)
        ref = FA.strict_core_aniso_diag_fast(Xt, wt, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean")["est"].cpu().numpy()
        sk, af = FSA.fast_skip_aniso_mcd(Xt, wt, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", skip_tau=3.0, return_active_frac=True)
        sk = sk.cpu().numpy()
        skw, _ = FSA.fast_skip_aniso_mcd(Xt, wt, tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", skip_tau=3.0, return_active_frac=True)
        skw = skw.cpu().numpy()
        cm = FSA._coord_median(Xt, None).cpu().numpy()
        bk_check[reg] = {
            "active_frac": round(af, 4),
            "ref_med": float(np.median(np.linalg.norm(ref - gt_np, axis=1))),
            "fast_skip_mean_med": float(np.median(np.linalg.norm(sk - gt_np, axis=1))),
            "fast_skip_wgm_med": float(np.median(np.linalg.norm(skw - gt_np, axis=1))),
            "cmed_med": float(np.median(np.linalg.norm(cm - gt_np, axis=1))),
        }
        print(f"  [Breakdown {reg:18s}] act={af:.3f} | ref={bk_check[reg]['ref_med']:.5f} skip_mean={bk_check[reg]['fast_skip_mean_med']:.5f} skip_wgm={bk_check[reg]['fast_skip_wgm_med']:.5f} cmed={bk_check[reg]['cmed_med']:.5f}", flush=True)
    return {"timing": results, "breakdown_check": bk_check}


# ==============================================================================
# PART 2 & 3: HELD-OUT VAL TUNING + VGGT DEEP DIAGNOSIS
# ==============================================================================
def umeyama_sim3(src, dst):
    """Estimate s, R, t such that s * src @ R.T + t ~= dst."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = np.mean(np.sum(xs ** 2, axis=1))
    cov = (xd.T @ xs) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def build_vggt_sets_diag(model, dev, imgpaths, gt_depths, gt_poses, intr,
                         head="world_points", rel_depth_tol=None, grid_step=8, min_cand=3):
    """Flexible VGGT candidate builder supporting world_points vs depth+camera unprojection,
    and optional rel_depth_tol (None = pure geometric reprojection without pre-filtering)."""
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
    if dep.ndim == 5:
        dep = dep[0]
    if dep.shape[-1] == 1:
        dep_2d = dep[..., 0]
    else:
        dep_2d = dep

    if head == "world_points":
        wp = pred["world_points"].detach().float().cpu().numpy()
        wc = pred["world_points_conf"].detach().float().cpu().numpy()
        if wp.ndim == 5: wp = wp[0]
        if wc.ndim == 4: wc = wc[0]
    else:
        # Depth + camera unprojection head
        dep_in = dep_2d[..., None]
        wp = unproject_depth_map_to_point_map(dep_in, ext, K)
        wc = pred["depth_conf"].detach().float().cpu().numpy()
        if wc.ndim == 4: wc = wc[0]

    S, Hd, Wd, _ = wp.shape
    sx, sy = 640.0 / float(Wd), 480.0 / float(Hd)

    # Align VGGT global frame to GT world frame using Sim(3) on all valid reference points
    all_pred_ref, all_gt_ref = [], []
    per_view = []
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
        if not np.any(valid):
            per_view.append(None)
            continue
        yy, xx, uu, vv, zg = yy[valid], xx[valid], uu[valid], vv[valid], zg[valid]
        gt_cam = np.stack([(uu - CX) / FX * zg, (vv - CY) / FY * zg, zg], axis=1)
        gt_w = gt_cam @ R_gt.T + t_gt[None, :]
        Pa = wp[a, yy, xx]
        all_pred_ref.append(Pa)
        all_gt_ref.append(gt_w)
        per_view.append((yy, xx, zg, gt_w, Pa))

    if not all_pred_ref:
        return None
    P_all = np.concatenate(all_pred_ref, axis=0)
    G_all = np.concatenate(all_gt_ref, axis=0)
    # Robust Sim(3) alignment (2-stage trimmed Umeyama)
    s_al, R_al, t_al = umeyama_sim3(P_all, G_all)
    res0 = np.linalg.norm(s_al * (P_all @ R_al.T) + t_al - G_all, axis=1)
    inl = res0 <= np.percentile(res0, 75)
    if inl.sum() >= 20:
        s_al, R_al, t_al = umeyama_sim3(P_all[inl], G_all[inl])

    wp_al = s_al * np.einsum("shwi,ji->shwj", wp, R_al) + t_al[None, None, None, :]

    X_list, w_list, m_list, gt_list, dep_list = [], [], [], [], []
    for a in range(S):
        if per_view[a] is None:
            continue
        yy, xx, zg, gt_w, Pa_raw = per_view[a]
        M = len(yy)
        cand_x = [wp_al[a, yy, xx]]
        cand_w = [wc[a, yy, xx]]
        cand_m = [np.ones(M, dtype=bool)]
        for b in range(S):
            if b == a:
                continue
            Rb, tb = ext[b, :3, :3], ext[b, :3, 3]
            Pc = Pa_raw @ Rb.T + tb[None, :]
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
            cand_x.append(wp_al[b, pyi, pxi])
            cand_w.append(wc[b, pyi, pxi])
            cand_m.append(ok)
        Xs = np.stack(cand_x, axis=1)
        ws = np.stack(cand_w, axis=1)
        ms = np.stack(cand_m, axis=1)
        keep = ms.sum(axis=1) >= min_cand
        if not np.any(keep):
            continue
        X_list.append(Xs[keep])
        w_list.append(np.maximum(ws[keep], 1e-6))
        m_list.append(ms[keep])
        gt_list.append(gt_w[keep])
        dep_list.append(zg[keep])

    if not X_list:
        return None
    X = np.concatenate(X_list, axis=0)
    w = np.concatenate(w_list, axis=0)
    mask = np.concatenate(m_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    depths = np.concatenate(dep_list, axis=0)
    if len(X) > 10000:
        pick = np.random.RandomState(42).choice(len(X), 10000, replace=False)
        X, w, mask, gt, depths = X[pick], w[pick], mask[pick], gt[pick], depths[pick]
    return X, w, mask, gt, depths


def load_val_scene(kind, name, stride=40, nfr=10, seq="seq-02", max_frame_idx=None):
    if kind == "7scenes":
        seq_dir = f"{DATA_ROOT}/7scenes/{name}/{seq}"
        frames = [i * stride for i in range(nfr)]
        imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames]
        imgpaths = [p for p in imgpaths if os.path.exists(p)]
        frames = [int(os.path.basename(p).split("-")[1].split(".")[0]) for p in imgpaths]
        gt_depths, gt_poses = [], []
        for fi in frames:
            d, P = J1.load_gt_frame(seq_dir, fi)
            d = np.where((d == 65535) | (d <= 0), 0.0, d / 1000.0)
            gt_depths.append(d)
            gt_poses.append(P)
        return imgpaths, gt_depths, gt_poses, (585.0, 585.0, 320.0, 240.0), seq_dir, frames
    else:
        seq_dir = f"{DATA_ROOT}/tum/{name}"
        trip = J2.associate_triplets(seq_dir, step=1, nfr=10000)
        if max_frame_idx is not None:
            trip = trip[:max_frame_idx]
        idx = np.linspace(0, len(trip) - 1, min(nfr, len(trip))).astype(int)
        sub = [trip[i] for i in idx]
        imgpaths = [f"{seq_dir}/{r}" for r, _, _ in sub]
        gt_depths, gt_poses = [], []
        for _, dp, pq in sub:
            from PIL import Image as PILImage
            d = np.array(PILImage.open(f"{seq_dir}/{dp}")).astype(np.float64) / 5000.0
            P = J2.pose_vec_to_mat(pq) if hasattr(J2, "pose_vec_to_mat") else J3.tum_pose_to_mat(pq)
            gt_depths.append(d)
            gt_poses.append(P)
        cam = "freiburg2" if "freiburg2" in name else "freiburg3"
        return imgpaths, gt_depths, gt_poses, J2.INTR[cam], seq_dir, list(range(len(imgpaths)))


def eval_variant_grid(X, w, mask, gt, depths, dev):
    Xt = torch.tensor(X, device=dev, dtype=torch.float32)
    wt = torch.tensor(w, device=dev, dtype=torch.float32)
    mt = torch.tensor(mask, device=dev, dtype=torch.bool)
    out = {}
    with torch.no_grad():
        out["coord_median"] = ext_metrics(FSA._coord_median(Xt, mt).cpu().numpy(), gt, depths)
        out["wgm"] = ext_metrics(batched_wgeomedian(Xt, wt, mask=mt, it=60).cpu().numpy(), gt, depths)
        out["conf_mean"] = ext_metrics(batched_conf_mean(Xt, wt, mask=mt).cpu().numpy(), gt, depths)

        # Sweep principled anisotropic MCD configs on held-out val
        grid = [
            ("orig_tukey_wgm_c2", dict(tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1, adaptive_ridge=False, skip_tau=0.0)),
            ("orig_ft_wgm_c2", dict(tau1=1.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1, adaptive_ridge=False, skip_tau=0.0)),
            ("orig_ft_mean_c2", dict(tau1=1.0, tau2=3.5, cap=2.0, fusion="mean", ridge=0.1, adaptive_ridge=False, skip_tau=0.0)),
            ("ft_wgm_c4_ar", dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, skip_tau=0.0)),
            ("ft_mean_c4_ar", dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", ridge=0.15, adaptive_ridge=True, skip_tau=0.0)),
            ("ft_wgm_c6_ar", dict(tau1=1.0, tau2=3.5, cap=6.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, skip_tau=0.0)),
            ("ft_mean_c6_ar", dict(tau1=1.0, tau2=3.5, cap=6.0, fusion="mean", ridge=0.15, adaptive_ridge=True, skip_tau=0.0)),
            ("ft_wgm_c10_ar", dict(tau1=1.5, tau2=3.5, cap=10.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, skip_tau=0.0)),
            ("ft_mean_c10_ar", dict(tau1=1.5, tau2=3.5, cap=10.0, fusion="mean", ridge=0.15, adaptive_ridge=True, skip_tau=0.0)),
            ("ft_wgm_c6_t30_ar", dict(tau1=1.0, tau2=3.0, cap=6.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, skip_tau=0.0)),
            ("fast_skip30_wgm_c6", dict(tau1=1.0, tau2=3.5, cap=6.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, skip_tau=3.0)),
            ("fast_skip30_mean_c6", dict(tau1=1.0, tau2=3.5, cap=6.0, fusion="mean", ridge=0.15, adaptive_ridge=True, skip_tau=3.0)),
            ("ft_wgm_c6_wp2", dict(tau1=1.0, tau2=3.5, cap=6.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, w_power=2.0, skip_tau=0.0)),
        ]
        for name, kw in grid:
            est = FSA.fast_skip_aniso_mcd(Xt, wt, mt, **kw).cpu().numpy()
            out[name] = ext_metrics(est, gt, depths)

        # Also check conflict stratum (r_max / s > 3.0)
        mc = FSA._coord_median(Xt, mt)
        rc = torch.linalg.norm(Xt - mc[:, None, :], dim=2)
        sc = RC._nanmed(rc, mt).clamp_min(1e-12)
        rmax = torch.where(mt, rc, torch.zeros_like(rc)).max(dim=1).values
        conflict = (rmax > 3.0 * sc).cpu().numpy()
        out["_conflict_frac"] = float(np.mean(conflict))
        if conflict.sum() >= 50:
            out["_conflict_cmed"] = ext_metrics(mc.cpu().numpy()[conflict], gt[conflict], depths[conflict])
            est_c6 = FSA.fast_skip_aniso_mcd(Xt, wt, mt, tau1=1.0, tau2=3.5, cap=6.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, skip_tau=0.0).cpu().numpy()
            out["_conflict_ft_wgm_c6"] = ext_metrics(est_c6[conflict], gt[conflict], depths[conflict])
            est_orig = FSA.fast_skip_aniso_mcd(Xt, wt, mt, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1, adaptive_ridge=False, skip_tau=0.0).cpu().numpy()
            out["_conflict_orig"] = ext_metrics(est_orig[conflict], gt[conflict], depths[conflict])
    return out


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ALL = {}
    ALL["speed_bench"] = run_speed_bench(dev)
    save_json(f"{OUT_DIR}/summary_job13a_val_speed.json", ALL)

    val_scenes = [
        ("7scenes", "chess", dict(stride=40, nfr=10, seq="seq-02")),
        ("7scenes", "stairs", dict(stride=40, nfr=10, seq="seq-02")),
        ("tum", "rgbd_dataset_freiburg3_walking_static", dict(nfr=10, max_frame_idx=300)),
        ("tum", "rgbd_dataset_freiburg2_xyz", dict(nfr=10, max_frame_idx=600)),
    ]

    print("\n=== PART 2: HELD-OUT VAL TUNING (MASt3R & DUSt3R) ===", flush=True)
    ALL["val_tuning"] = {}
    for bb in ("mast3r", "dust3r"):
        model = AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval() if bb == "mast3r" else AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()
        ALL["val_tuning"][bb] = {}
        for kind, name, kw in val_scenes:
            try:
                imgpaths, gt_depths, gt_poses, intr, seq_dir, frames = load_val_scene(kind, name, **kw)
                images = load_images(imgpaths, size=512, verbose=False)
                pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                out_inf = inference(pairs, model, dev, batch_size=8, verbose=False)
                built = J7_build(out_inf, imgpaths, gt_depths, gt_poses, intr)
                if built is None:
                    continue
                X, w, gt, depths = built
                mask = np.ones(w.shape, dtype=bool)
                res = eval_variant_grid(X, w, mask, gt, depths, dev)
                # Also check adv_40 on first 2000 sets
                Xc, wc = apply_contamination(X[:2000], w[:2000], mask[:2000], regime="adv_40", seed=13)
                Xt = torch.tensor(Xc, device=dev, dtype=torch.float32)
                wt = torch.tensor(wc, device=dev, dtype=torch.float32)
                mt = torch.ones_like(wt, dtype=torch.bool)
                res["_adv40_cmed"] = ext_metrics(FSA._coord_median(Xt, mt).cpu().numpy(), gt[:2000])
                res["_adv40_ft_wgm_c6"] = ext_metrics(FSA.fast_skip_aniso_mcd(Xt, wt, mt, tau1=1.0, tau2=3.5, cap=6.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, skip_tau=3.0).cpu().numpy(), gt[:2000])
                res["_adv40_orig"] = ext_metrics(FSA.fast_skip_aniso_mcd(Xt, wt, mt, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1, adaptive_ridge=False, skip_tau=0.0).cpu().numpy(), gt[:2000])

                ALL["val_tuning"][bb][f"{kind}_{name}"] = res
                print(f"  [{bb} {name}] n={len(X)} conflict={res['_conflict_frac']:.2f} | "
                      f"cmed={res['coord_median']['median']*100:.2f}cm (p90={res['coord_median']['p90']*100:.1f}) | "
                      f"orig={res['orig_tukey_wgm_c2']['median']*100:.2f}cm (p90={res['orig_tukey_wgm_c2']['p90']*100:.1f}) | "
                      f"ft_c6={res['ft_wgm_c6_ar']['median']*100:.2f}cm (p90={res['ft_wgm_c6_ar']['p90']*100:.1f}) | "
                      f"skip_c6={res['fast_skip30_wgm_c6']['median']*100:.2f}cm | "
                      f"adv40: cmed={res['_adv40_cmed']['median']*100:.2f} vs skip_c6={res['_adv40_ft_wgm_c6']['median']*100:.2f}", flush=True)
            except Exception as ex:
                print(f"  [ERR] {bb} {name}: {ex}", flush=True)
                traceback.print_exc()
        del model
        torch.cuda.empty_cache()
        save_json(f"{OUT_DIR}/summary_job13a_val_speed.json", ALL)

    print("\n=== PART 3: VGGT DEEP DIAGNOSIS ON HELD-OUT VAL ===", flush=True)
    vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
    ALL["vggt_diag"] = {}
    for kind, name, kw in val_scenes:
        imgpaths, gt_depths, gt_poses, intr, _, _ = load_val_scene(kind, name, **kw)
        ALL["vggt_diag"][f"{kind}_{name}"] = {}
        for tag, head, tol in [
            ("wp_tol10", "world_points", 0.10),
            ("wp_tol50", "world_points", 0.50),
            ("wp_notol", "world_points", None),
            ("dep_notol", "depth", None),
        ]:
            try:
                built = build_vggt_sets_diag(vggt, dev, imgpaths, gt_depths, gt_poses, intr, head=head, rel_depth_tol=tol)
                if built is None:
                    continue
                X, w, mask, gt, depths = built
                # Confidence-error correlation
                errs_all = np.linalg.norm(X - gt[:, None, :], axis=2)
                valid_m = mask & np.isfinite(errs_all) & np.isfinite(w)
                rho = float(spearmanr(w[valid_m], errs_all[valid_m]).statistic) if valid_m.sum() > 20 else 0.0
                res = eval_variant_grid(X, w, mask, gt, depths, dev)
                res["_conf_err_spearman"] = round(rho, 4)
                ALL["vggt_diag"][f"{kind}_{name}"][tag] = res
                print(f"  [VGGT {name} {tag:10s}] n={len(X)} conflict={res['_conflict_frac']:.2f} rho(w,err)={rho:+.3f} | "
                      f"cmed={res['coord_median']['median']*100:.2f}cm (p90={res['coord_median']['p90']*100:.1f}) | "
                      f"wgm={res['wgm']['median']*100:.2f}cm (p90={res['wgm']['p90']*100:.1f}) | "
                      f"orig={res['orig_tukey_wgm_c2']['median']*100:.2f}cm | "
                      f"ft_c6={res['ft_wgm_c6_ar']['median']*100:.2f}cm (p90={res['ft_wgm_c6_ar']['p90']*100:.1f}) | "
                      f"wp2={res['ft_wgm_c6_wp2']['median']*100:.2f}cm", flush=True)
            except Exception as ex:
                print(f"  [ERR VGGT] {name} {tag}: {ex}", flush=True)
                traceback.print_exc()
    del vggt
    torch.cuda.empty_cache()
    save_json(f"{OUT_DIR}/summary_job13a_val_speed.json", ALL)
    print("=== DONE JOB 13A ===", flush=True)


def J7_build(out, imgpaths, gt_depths, gt_poses, intr):
    from experiments import run_job7_aniso_mcd_real as J7
    built = J7.build_downstream_sets(out, imgpaths, gt_depths, gt_poses, intr)
    if built is None:
        return None
    X, w, gt, vids, cams = built
    depths = np.linalg.norm(cams, axis=1)
    # Align X to GT world frame using robust Sim(3) for pointmap error evaluation
    m0 = np.median(X, axis=1)
    s_al, R_al, t_al = umeyama_sim3(m0, gt)
    r0 = np.linalg.norm(s_al * (m0 @ R_al.T) + t_al - gt, axis=1)
    inl = r0 <= np.percentile(r0, 75)
    if inl.sum() >= 20:
        s_al, R_al, t_al = umeyama_sim3(m0[inl], gt[inl])
    X_al = s_al * np.einsum("mni,ji->mnj", X, R_al) + t_al[None, None, :]
    return X_al, w, gt, depths


if __name__ == "__main__":
    main()
