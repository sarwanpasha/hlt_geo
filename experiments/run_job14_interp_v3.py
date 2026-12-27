import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 14 (hgI_interp_v3): ICCV-grade Pillar 5 Interpretability & High-Precision Hallucination Detection.

Part A: Multi-backbone (MASt3R, DUSt3R, VGGT-1B) x Multi-scene (7-Scenes wide-baseline stride=20 [7 scenes]
        + TUM RGB-D hard regimes [7 sequences: static, dynamic, low-texture]):
  1. Per-view failure & hallucination detection (AUROC, AUPRC, lift, P@1/5/10%, FPR@95TPR, LOSO-Platt ECE)
     with bootstrap 95% CIs across scenes.
  2. Backbone failure-mode fingerprinting via strict 50%-core eigenvalue spectrum & ray alignment.
  3. Learned anisotropic covariance as a calibrated 3D uncertainty map:
     sparsification (AUSE, Spearman rho) + directional 3D Gaussian NLL & 95% ellipsoid coverage (LOSO alpha).

Part B: Dense full-image multi-view stacks (MASt3R + DUSt3R across 7 showcase scenes incl. EndoNeRF):
  1. Per-view-region (16x16 patch) failure & hallucination detection (AUROC, AUPRC, P@5/10%, FPR@95TPR).
  2. Geometric/semantic region breakdown (occlusion edges, low-texture, specular glare, far depth, interior,
     and surgical tool vs soft tissue on EndoNeRF).
  3. Per-view attribution ranking (Spearman rho of view-mean Mahalanobis residual vs true view error).
  4. Compact spatial map .npz exports for publication-quality large-font figures.
"""
import os
import sys
import glob
import json
import time
import traceback
from collections import defaultdict

import numpy as np
import torch
import cv2
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.linear_model import LogisticRegression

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

from experiments import run_job1_7scenes_wb as J1
from experiments import run_job2_tum_hard as J2
from experiments import run_job5_interpretability as J5
from hltgeo.fast_aniso import strict_core_aniso_diag_fast
from hltgeo.round2_common import save_json, save_summary_csv

OUT_DIR = f"{RESULTS_ROOT}/job14"
os.makedirs(OUT_DIR, exist_ok=True)
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
W0, H0 = 640, 480
CHI2_3_95 = 7.814727903251179


def compute_det_metrics(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    v = np.isfinite(y_score)
    y_true, y_score = y_true[v], y_score[v]
    n = len(y_true)
    pos = int(y_true.sum())
    pr = float(pos / max(n, 1))
    if pos == 0 or pos == n:
        return {
            "auroc": None, "auprc": None, "ap_lift": None, "pos_rate": pr,
            "p_at_1": None, "p_at_5": None, "p_at_10": None, "fpr_at_95": None, "n": n,
        }
    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))
    order = np.argsort(-y_score, kind="mergesort")
    y_ord = y_true[order]
    k1 = max(1, int(0.01 * n))
    k5 = max(1, int(0.05 * n))
    k10 = max(1, int(0.10 * n))
    p1 = float(y_ord[:k1].mean())
    p5 = float(y_ord[:k5].mean())
    p10 = float(y_ord[:k10].mean())
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx95 = np.searchsorted(tpr, 0.95, side="left")
    fpr95 = float(fpr[min(idx95, len(fpr) - 1)])
    return {
        "auroc": auroc, "auprc": auprc, "ap_lift": float(auprc / max(pr, 1e-12)),
        "pos_rate": pr, "p_at_1": p1, "p_at_5": p5, "p_at_10": p10,
        "fpr_at_95": fpr95, "n": n,
    }


def compute_ece(y_true, probs, n_bins=15):
    y_true = np.asarray(y_true, dtype=np.float64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return None
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if m.any():
            ece += (m.sum() / n) * abs(y_true[m].mean() - probs[m].mean())
    return float(ece)


def bootstrap_ci_scenes(vals, n_boot=2000, seed=0):
    arr = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "n_scenes": 0}
    if len(arr) == 1:
        return {"mean": float(arr[0]), "ci_lo": float(arr[0]), "ci_hi": float(arr[0]), "n_scenes": 1}
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "n_scenes": int(len(arr)),
    }


def run_diag_batched(X, w, mask, dev, chunk=32768):
    M, K, _ = X.shape
    out = {}
    with torch.no_grad():
        for st in range(0, M, chunk):
            en = min(M, st + chunk)
            Xt = torch.as_tensor(X[st:en], dtype=torch.float32, device=dev)
            wt = torch.as_tensor(w[st:en], dtype=torch.float32, device=dev)
            mt = torch.as_tensor(mask[st:en], dtype=torch.bool, device=dev)
            d = strict_core_aniso_diag_fast(Xt, wt, mt, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1)
            for k, v in d.items():
                arr = v.detach().cpu().numpy()
                if k not in out:
                    out[k] = np.empty((M,) + arr.shape[1:], dtype=arr.dtype)
                out[k][st:en] = arr
    return out


def build_7scenes_sets_with_rays(out, frames, seq_dir, grid_step=8, max_sets=10000):
    v1 = out["view1"]
    p1 = out["pred1"]
    def get(d, k, idx):
        x = d[k][idx]
        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    nP = len(p1["pts3d"]) if isinstance(p1["pts3d"], (list, tuple)) else p1["pts3d"].shape[0]
    gt_cache = {fi: J1.load_gt_frame(seq_dir, fi) for fi in frames}
    by_view = {a: [] for a in range(len(frames))}
    for idx in range(nP):
        a = int(get(v1, "idx", idx))
        if a in by_view:
            by_view[a].append(idx)

    # Global scale calibration
    ratios = []
    rng = np.random.RandomState(0)
    for a, pids in by_view.items():
        if not pids:
            continue
        dmap, _ = gt_cache[frames[a]]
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
                zg = dmap[v, u]
                if zg <= 0 or zg == 65535:
                    continue
                zg_m = zg / 1000.0
                zm = float(pts[py, px, 2])
                if 0.05 < zm < 15.0 and 0.05 < zg_m < 10.0:
                    ratios.append(zg_m / zm)
    scale = float(np.median(ratios)) if ratios else 1.0

    X_list, w_list, gt_list, ray_list = [], [], [], []
    N_target = max((len(pids) for pids in by_view.values()), default=0)
    if N_target < 4:
        return None
    for a, pids in by_view.items():
        if len(pids) != N_target:
            continue
        dmap, P = gt_cache[frames[a]]
        R, t = P[:3, :3], P[:3, 3]
        pts_stack = np.stack([get(p1, "pts3d", idx) * scale for idx in pids], axis=0)
        conf_stack = np.stack([get(p1, "conf", idx) for idx in pids], axis=0)
        K, Hs, Ws, _ = pts_stack.shape
        sx, sy = W0 / float(Ws), H0 / float(Hs)
        yy, xx = np.meshgrid(np.arange(0, Hs, grid_step), np.arange(0, Ws, grid_step), indexing="ij")
        yy, xx = yy.ravel(), xx.ravel()
        uu = np.clip((xx * sx).astype(int), 0, W0 - 1)
        vv = np.clip((yy * sy).astype(int), 0, H0 - 1)
        zg = dmap[vv, uu]
        valid = (zg > 50) & (zg < 8000) & (zg != 65535)
        if not np.any(valid):
            continue
        yy, xx, uu, vv = yy[valid], xx[valid], uu[valid], vv[valid]
        zg_m = zg[valid] / 1000.0
        gt_cam = np.stack([(uu - J1.CX) / J1.FX * zg_m, (vv - J1.CY) / J1.FY * zg_m, zg_m], axis=1)
        gt_w = gt_cam @ R.T + t[None, :]
        ray_w = gt_w - t[None, :]
        ray_w = ray_w / (np.linalg.norm(ray_w, axis=1, keepdims=True) + 1e-12)
        cand_cam = pts_stack[:, yy, xx, :].transpose(1, 0, 2)
        cand_w = np.einsum("mkj,ij->mki", cand_cam, R) + t[None, None, :]
        cand_c = np.maximum(conf_stack[:, yy, xx].T, 1e-6)
        X_list.append(cand_w)
        w_list.append(cand_c)
        gt_list.append(gt_w)
        ray_list.append(ray_w)
    if not X_list:
        return None
    X = np.concatenate(X_list, axis=0)
    w = np.concatenate(w_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    rays = np.concatenate(ray_list, axis=0)
    if len(X) > max_sets:
        idx = np.random.RandomState(42).choice(len(X), max_sets, replace=False)
        X, w, gt, rays = X[idx], w[idx], gt[idx], rays[idx]
    mask = np.ones(w.shape, dtype=bool)
    return X, w, mask, gt, rays, scale


def build_tum_pair_sets_with_rays(out, gtinfo, intr, grid_step=8, max_sets=10000):
    FX, FY, CX, CY = intr
    v1, p1 = out["view1"], out["pred1"]
    def get(d, k, idx):
        x = d[k][idx]
        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    nP = len(p1["pts3d"]) if isinstance(p1["pts3d"], (list, tuple)) else p1["pts3d"].shape[0]
    by_view = defaultdict(list)
    for idx in range(nP):
        by_view[int(get(v1, "idx", idx))].append(idx)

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

    N_target = max((len(v) for v in by_view.values()), default=0)
    X_list, w_list, gt_list, ray_list = [], [], [], []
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
        ray_w = gt_w - t[None, :]
        ray_w = ray_w / (np.linalg.norm(ray_w, axis=1, keepdims=True) + 1e-12)
        cand_cam = pts_stack[:, yy, xx, :].transpose(1, 0, 2)
        cand_w = np.einsum("mkj,ij->mki", cand_cam, R) + t[None, None, :]
        cand_c = np.maximum(conf_stack[:, yy, xx].T, 1e-6)
        X_list.append(cand_w)
        w_list.append(cand_c)
        gt_list.append(gt_w)
        ray_list.append(ray_w)
    if not X_list:
        return None
    X = np.concatenate(X_list, axis=0)
    w = np.concatenate(w_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    rays = np.concatenate(ray_list, axis=0)
    if len(X) > max_sets:
        idx = np.random.RandomState(42).choice(len(X), max_sets, replace=False)
        X, w, gt, rays = X[idx], w[idx], gt[idx], rays[idx]
    mask = np.ones(w.shape, dtype=bool)
    return X, w, mask, gt, rays, scale


def build_vggt_sets_with_rays(pred, gtinfo, intr, vox=0.05, grid_step=6, max_sets=8000):
    FX, FY, CX, CY = intr
    def tonp(x):
        return x.detach().float().cpu().numpy()
    dep = tonp(pred["depth"])
    dcf = tonp(pred["depth_conf"])
    if dep.ndim == 5:
        dep, dcf = dep[0], dcf[0]
    if dep.shape[-1] == 1:
        dep = dep[..., 0]
    S, Hd, Wd = dep.shape
    sxg, syg = W0 / float(Wd), H0 / float(Hd)
    intr_pred = pred.get("intrinsic", None)
    if intr_pred is not None:
        intr_pred = tonp(intr_pred)
        if intr_pred.ndim == 4:
            intr_pred = intr_pred[0]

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

    buckets_X, buckets_w, buckets_gt, buckets_t = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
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
                buckets_t[key].append(t)

    valid_keys = [k for k, v in buckets_X.items() if len(v) >= 6]
    if not valid_keys:
        return None
    if len(valid_keys) > max_sets:
        valid_keys = [valid_keys[i] for i in np.random.RandomState(42).choice(len(valid_keys), max_sets, replace=False)]
    max_n = min(32, max(len(buckets_X[k]) for k in valid_keys))
    M = len(valid_keys)
    X = np.zeros((M, max_n, 3), dtype=np.float64)
    w = np.zeros((M, max_n), dtype=np.float64)
    mask = np.zeros((M, max_n), dtype=bool)
    gt = np.zeros((M, 3), dtype=np.float64)
    rays = np.zeros((M, 3), dtype=np.float64)
    for i, k in enumerate(valid_keys):
        arr_x = np.asarray(buckets_X[k][:max_n])
        arr_w = np.asarray(buckets_w[k][:max_n])
        nv = len(arr_x)
        X[i, :nv] = arr_x
        w[i, :nv] = np.maximum(arr_w, 1e-6)
        mask[i, :nv] = True
        gt[i] = np.median(np.asarray(buckets_gt[k]), axis=0)
        t_bar = np.mean(np.asarray(buckets_t[k]), axis=0)
        rv = gt[i] - t_bar
        rays[i] = rv / (np.linalg.norm(rv) + 1e-12)
    return X, w, mask, gt, rays, scale


def build_view_scores(X, w, mask, dg):
    """Compute all 11 fixed-formula view-level detectors on valid entries."""
    M, K, _ = X.shape
    m_f = mask.astype(np.float64)
    cnt = np.maximum(m_f.sum(axis=1, keepdims=True), 1.0)
    # Sample mean & isotropic std (ensemble disagreement / view variance)
    x_mean = (X * m_f[..., None]).sum(axis=1, keepdims=True) / cnt[..., None]
    mean_dist = np.linalg.norm(X - x_mean, axis=2)
    view_std = np.sqrt(np.maximum(((mean_dist ** 2) * m_f).sum(axis=1, keepdims=True) / np.maximum(cnt - 1.0, 1.0), 1e-12))
    mean_norm_dist = mean_dist / view_std

    # Coordinate median & isotropic MAD
    X_nan = np.where(mask[..., None], X, np.nan)
    cm_med = np.nanmedian(X_nan, axis=1, keepdims=True)
    cm_res = np.linalg.norm(X - cm_med, axis=2)
    cm_res_nan = np.where(mask, cm_res, np.nan)
    cm_mad = np.maximum(np.nanmedian(cm_res_nan, axis=1, keepdims=True), 1e-12)
    cm_norm_res = cm_res / cm_mad

    # Confidence relative to per-pixel median
    w_nan = np.where(mask, w, np.nan)
    w_med = np.maximum(np.nanmedian(w_nan, axis=1, keepdims=True), 1e-12)
    rel_c = np.clip(w / w_med, 0.0, 20.0)
    inv_c = 1.0 / np.maximum(w, 1e-6)

    u = dg["u"].astype(np.float64)
    dM = dg["dM"].astype(np.float64)
    g = dg["gate_g"].astype(np.float64)
    supp = 1.0 - g

    s_p = dg["scale_s"].astype(np.float64)[:, None]
    vol_p = dg["aniso_volume"].astype(np.float64)[:, None]
    est_res = np.linalg.norm(X - dg["est"].astype(np.float64)[:, None, :], axis=2)
    metric_aniso = s_p * u
    vol_dM = vol_p * dM

    return {
        "ours_metric_aniso": metric_aniso,
        "ours_vol_dM": vol_dM,
        "ours_est_res": est_res,
        "ours_u": u,
        "ours_dM": dM,
        "ours_gate_supp": supp,
        "ours_overconf_metric": rel_c * metric_aniso,
        "ours_overconf_u": rel_c * u,
        "ours_overconf_dM": rel_c * dM,
        "ours_overconf_gate": rel_c * supp,
        "baseline_raw_inv_conf": inv_c,
        "baseline_view_var_dist": mean_dist,
        "baseline_view_var_norm": mean_norm_dist,
        "baseline_cm_res": cm_res,
        "baseline_cm_norm_res": cm_norm_res,
        "baseline_conf_x_cm_res": rel_c * cm_res,
    }


def sparsification_ause(err, unc, n_steps=20):
    err = np.asarray(err, dtype=np.float64)
    unc = np.asarray(unc, dtype=np.float64)
    v = np.isfinite(err) & np.isfinite(unc)
    err, unc = err[v], unc[v]
    n = len(err)
    if n < 20:
        return {"ause": None, "spearman_rho": None, "fracs": [], "model_curve": [], "oracle_curve": []}
    fracs = np.linspace(0.0, 0.95, n_steps)
    ord_u = np.argsort(-unc)
    ord_o = np.argsort(-err)
    e_u = err[ord_u]
    e_o = err[ord_o]
    # Normalize by initial mean error (standard AUSE definition)
    e0 = max(float(err.mean()), 1e-12)
    mc, oc = [], []
    for f in fracs:
        rem = int(f * n)
        mc.append(float(e_u[rem:].mean() / e0))
        oc.append(float(e_o[rem:].mean() / e0))
    ause = float(np.trapezoid(np.array(mc) - np.array(oc), fracs))
    rho = float(spearmanr(unc, err).statistic)
    return {
        "ause": ause, "spearman_rho": rho,
        "fracs": [float(x) for x in fracs],
        "model_curve": mc, "oracle_curve": oc,
    }


def compute_3d_nll_stats(X, w, mask, gt, dg):
    """Compute per-pixel quadratic forms & log-determinants for LOSO 3D directional Gaussian NLL."""
    M, K, _ = X.shape
    err = dg["est"].astype(np.float64) - gt.astype(np.float64)  # [M, 3]
    err_sq = (err ** 2).sum(axis=1)
    C = dg["cov"].astype(np.float64)  # [M, 3, 3]
    ev = np.maximum(dg["eigvals"].astype(np.float64), 1e-10)  # [M, 3]

    # 1. Learned anisotropic covariance Sigma_core
    # Eigen-based inverse for numerical stability
    # Recompute exact eigh in float64
    ev64, V64 = np.linalg.eigh(C)
    ev64 = np.maximum(ev64, 1e-10)
    proj = np.einsum("mi,mij->mj", err, V64)
    q_aniso = ((proj ** 2) / ev64).sum(axis=1)
    logdet_aniso = np.log(ev64).sum(axis=1)

    # 2. Equal-trace isotropic covariance: (tr(C)/3) I
    tr_s = np.maximum(ev64.sum(axis=1) / 3.0, 1e-10)
    q_iso_tr = err_sq / tr_s
    logdet_iso_tr = 3.0 * np.log(tr_s)

    # 3. Equal-volume isotropic covariance: det(C)^(1/3) I
    vol_s = np.maximum(np.exp(logdet_aniso / 3.0), 1e-10)
    q_iso_vol = err_sq / vol_s
    logdet_iso_vol = logdet_aniso.copy()

    # 4. Unrobust sample covariance (with same 10% ridge for fair conditioning)
    m_f = mask.astype(np.float64)
    cnt = np.maximum(m_f.sum(axis=1, keepdims=True), 2.0)
    x_mean = (X * m_f[..., None]).sum(axis=1, keepdims=True) / cnt[..., None]
    Z = (X - x_mean) * m_f[..., None]
    Cs = np.einsum("mki,mkj->mij", Z, Z) / np.maximum(cnt[..., None] - 1.0, 1.0)
    iso_s = (Cs[:, 0, 0] + Cs[:, 1, 1] + Cs[:, 2, 2]) / 3.0
    Cs = 0.9 * Cs + 0.1 * iso_s[:, None, None] * np.eye(3)[None, :, :]
    evs, Vs = np.linalg.eigh(Cs)
    evs = np.maximum(evs, 1e-10)
    projs = np.einsum("mi,mij->mj", err, Vs)
    q_samp = ((projs ** 2) / evs).sum(axis=1)
    logdet_samp = np.log(evs).sum(axis=1)

    # 5. Backbone confidence isotropic covariance: (1 / mean_conf)^2 I
    c_mean = np.maximum((w * m_f).sum(axis=1) / np.maximum(m_f.sum(axis=1), 1.0), 1e-6)
    conf_s = np.maximum(1.0 / (c_mean ** 2), 1e-10)
    q_conf = err_sq / conf_s
    logdet_conf = 3.0 * np.log(conf_s)

    # Clip extreme top 0.5% q for stability of mean (report both raw median-trimmed and full)
    return {
        "ours_aniso_cov": (q_aniso, logdet_aniso),
        "iso_equal_trace": (q_iso_tr, logdet_iso_tr),
        "iso_equal_vol": (q_iso_vol, logdet_iso_vol),
        "sample_cov": (q_samp, logdet_samp),
        "backbone_conf_iso": (q_conf, logdet_conf),
    }


def analyze_candidate_set(X, w, mask, gt, rays, dev, abs_thr1=0.25, abs_thr2=0.50, hall_abs=0.15, hall_rel=0.10):
    dg = run_diag_batched(X, w, mask, dev)
    per_err = np.linalg.norm(X - gt[:, None, :], axis=2)  # [M, K]
    per_err_nan = np.where(mask, per_err, np.nan)
    pix_med_err = np.nanmedian(per_err_nan, axis=1, keepdims=True)
    fused_err = np.linalg.norm(dg["est"].astype(np.float64) - gt, axis=1)

    scores_2d = build_view_scores(X, w, mask, dg)
    mv = mask.ravel()
    w_v = w.ravel()[mv]
    e_v = per_err.ravel()[mv]
    em_v = np.broadcast_to(pix_med_err, per_err.shape).ravel()[mv]

    p75_w = np.percentile(w_v, 75)
    p50_w = np.percentile(w_v, 50)
    y_halluc = (e_v > hall_abs) & ((e_v - em_v) > hall_rel)
    tasks = {
        "view_halluc": y_halluc,
        "view_abs_025": e_v > abs_thr1,
        "view_abs_050": e_v > abs_thr2,
        "view_overconf25_halluc": (w_v >= p75_w) & y_halluc,
        "view_overconf50_halluc": (w_v >= p50_w) & y_halluc,
    }

    det_res = {}
    # Subsample up to 15000 valid view entries for LOSO Platt ECE (deterministic)
    rng = np.random.RandomState(123)
    n_tot = len(e_v)
    sub_idx = rng.choice(n_tot, min(15000, n_tot), replace=False)
    cal_pack = {"y": {t: y[sub_idx].astype(np.uint8) for t, y in tasks.items()}, "s": {}}

    for sname, s2d in scores_2d.items():
        sv = s2d.ravel()[mv]
        cal_pack["s"][sname] = sv[sub_idx].astype(np.float32)

    for tname, y in tasks.items():
        det_res[tname] = {}
        for sname, s2d in scores_2d.items():
            det_res[tname][sname] = compute_det_metrics(y, s2d.ravel()[mv])

    # Backbone failure-mode fingerprint
    ev = np.maximum(dg["eigvals"].astype(np.float64), 1e-12)  # ascending [l3, l2, l1]
    l3, l2, l1 = ev[:, 0], ev[:, 1], ev[:, 2]
    tr = np.maximum(l1 + l2 + l3, 1e-12)
    p = ev / tr[:, None]
    ent = -(p * np.log(np.maximum(p, 1e-12))).sum(axis=1)
    eff_rank = np.exp(ent)
    cos_t = np.abs((dg["v1"].astype(np.float64) * rays).sum(axis=1))
    err_vec = dg["est"].astype(np.float64) - gt
    err_ray = np.abs((err_vec * rays).sum(axis=1)) / (np.linalg.norm(err_vec, axis=1) + 1e-12)
    g_v = dg["gate_g"].ravel()[mv]
    gross_p = fused_err > abs_thr1

    fingerprint = {
        "n_pixels": int(len(X)),
        "n_valid_views_total": int(mv.sum()),
        "fused_med_err": float(np.median(fused_err)),
        "fused_p90_err": float(np.percentile(fused_err, 90)),
        "cos_theta_mean": float(cos_t.mean()),
        "cos_theta_median": float(np.median(cos_t)),
        "frac_cos_gt_08": float((cos_t > 0.8).mean()),
        "frac_cos_gt_09": float((cos_t > 0.9).mean()),
        "lam1_over_lam2_med": float(np.median(l1 / l2)),
        "lam1_over_lam2_p25": float(np.percentile(l1 / l2, 25)),
        "lam1_over_lam2_p75": float(np.percentile(l1 / l2, 75)),
        "lam1_over_trace_med": float(np.median(l1 / tr)),
        "lam2_over_lam3_med": float(np.median(l2 / l3)),
        "eff_rank_med": float(np.median(eff_rank)),
        "err_ray_align_mean": float(err_ray.mean()),
        "err_ray_align_gross": float(err_ray[gross_p].mean()) if gross_p.any() else None,
        "gate_hard_rej_frac": float((g_v == 0.0).mean()),
        "gate_soft_frac": float(((g_v > 0.0) & (g_v < 1.0)).mean()),
        "gate_full_frac": float((g_v == 1.0).mean()),
        "mean_supp_rate": float(dg["supp_rate"].mean()),
    }

    # Pixel-level uncertainty sparsification
    m_f = mask.astype(np.float64)
    cnt = np.maximum(m_f.sum(axis=1), 1.0)
    x_mean = (X * m_f[..., None]).sum(axis=1, keepdims=True) / cnt[:, None, None]
    view_var_std = np.sqrt(np.maximum((((X - x_mean) ** 2).sum(axis=2) * m_f).sum(axis=1) / np.maximum(cnt - 1.0, 1.0), 1e-12))
    cm_med = np.nanmedian(np.where(mask[..., None], X, np.nan), axis=1, keepdims=True)
    cm_res_mean = (np.linalg.norm(X - cm_med, axis=2) * m_f).sum(axis=1) / cnt
    inv_conf_mean = ((1.0 / np.maximum(w, 1e-6)) * m_f).sum(axis=1) / cnt

    pix_unc = {
        "ours_sqrt_tr": np.sqrt(tr),
        "ours_sqrt_lam1": np.sqrt(l1),
        "ours_aniso_vol": dg["aniso_volume"].astype(np.float64),
        "ours_scale_s": dg["scale_s"].astype(np.float64),
        "ours_combined_risk": dg["scale_s"].astype(np.float64) * (1.0 + dg["supp_rate"].astype(np.float64)),
        "ours_hybrid_vol_conf": dg["aniso_volume"].astype(np.float64) * inv_conf_mean,
        "ours_hybrid_tr_conf": np.sqrt(tr) * inv_conf_mean,
        "baseline_raw_inv_conf": inv_conf_mean,
        "baseline_view_var": view_var_std,
        "baseline_cm_res_mean": cm_res_mean,
    }
    spars = {k: sparsification_ause(fused_err, v) for k, v in pix_unc.items()}

    # 3D directional NLL stats
    nll_raw = compute_3d_nll_stats(X, w, mask, gt, dg)

    return {
        "detection": det_res,
        "fingerprint": fingerprint,
        "sparsification": spars,
        "cal_pack": cal_pack,
        "nll_raw": nll_raw,
    }


def eval_loso_ece_and_nll(scene_packs):
    """Leave-One-Scene-Out Platt calibration ECE and 3D directional Gaussian NLL (zero test leakage)."""
    snames = list(scene_packs.keys())
    if len(snames) < 2:
        return {}, {}

    # 1. LOSO Platt ECE
    ece_by_task = defaultdict(lambda: defaultdict(list))
    sample_tasks = list(scene_packs[snames[0]]["cal_pack"]["y"].keys())
    sample_sigs = list(scene_packs[snames[0]]["cal_pack"]["s"].keys())
    for tname in sample_tasks:
        for sig in sample_sigs:
            for hold in snames:
                y_tr = np.concatenate([scene_packs[s]["cal_pack"]["y"][tname] for s in snames if s != hold])
                x_tr = np.concatenate([scene_packs[s]["cal_pack"]["s"][sig] for s in snames if s != hold])
                y_te = scene_packs[hold]["cal_pack"]["y"][tname]
                x_te = scene_packs[hold]["cal_pack"]["s"][sig]
                if y_tr.sum() < 10 or (len(y_tr) - y_tr.sum()) < 10 or len(y_te) < 10:
                    continue
                x_tr_l = np.log1p(np.maximum(np.nan_to_num(x_tr, nan=0.0, posinf=1e4), 0.0))[:, None]
                x_te_l = np.log1p(np.maximum(np.nan_to_num(x_te, nan=0.0, posinf=1e4), 0.0))[:, None]
                try:
                    clf = LogisticRegression(C=1.0, max_iter=200)
                    clf.fit(x_tr_l, y_tr)
                    p_te = clf.predict_proba(x_te_l)[:, 1]
                    ece_by_task[tname][sig].append(compute_ece(y_te, p_te, n_bins=15))
                except Exception:
                    pass
    ece_summary = {
        t: {sig: bootstrap_ci_scenes(vals) for sig, vals in d.items()}
        for t, d in ece_by_task.items()
    }

    # 2. LOSO 3D Directional Gaussian NLL & 95% Ellipsoid Coverage
    cov_models = list(scene_packs[snames[0]]["nll_raw"].keys())
    nll_by_model = {m: [] for m in cov_models}
    cov95_by_model = {m: [] for m in cov_models}
    for m in cov_models:
        for hold in snames:
            # Fit scalar temperature alpha on training scenes (using 99th-pct trimmed mean for robustness)
            q_tr = np.concatenate([scene_packs[s]["nll_raw"][m][0] for s in snames if s != hold])
            q_tr = q_tr[np.isfinite(q_tr)]
            cap_tr = np.percentile(q_tr, 99.0)
            alpha = max(float(np.mean(np.minimum(q_tr, cap_tr)) / 3.0), 1e-10)

            q_te, ld_te = scene_packs[hold]["nll_raw"][m]
            v = np.isfinite(q_te) & np.isfinite(ld_te)
            q_te, ld_te = q_te[v], ld_te[v]
            # Evaluate trimmed (99th pct) NLL so 1 pathological pixel doesn't blow up mean, plus coverage95
            cap_te = np.percentile(q_te, 99.0)
            q_te_c = np.minimum(q_te, cap_te)
            nll = 0.5 * (3.0 * np.log(2.0 * np.pi) + 3.0 * np.log(alpha) + float(ld_te.mean()) + float((q_te_c / alpha).mean()))
            cov95 = float((q_te / alpha <= CHI2_3_95).mean())
            nll_by_model[m].append(nll)
            cov95_by_model[m].append(cov95)

    nll_summary = {
        m: {
            "nll_3d": bootstrap_ci_scenes(nll_by_model[m]),
            "coverage_95": bootstrap_ci_scenes(cov95_by_model[m]),
            "coverage_95_err": bootstrap_ci_scenes([abs(c - 0.95) for c in cov95_by_model[m]]),
        }
        for m in cov_models
    }
    return ece_summary, nll_summary


def aggregate_group(scene_packs):
    """Aggregate detection, fingerprint, sparsification across scenes with 95% bootstrap CIs."""
    snames = list(scene_packs.keys())
    if not snames:
        return {}
    tasks = list(scene_packs[snames[0]]["detection"].keys())
    sigs = list(scene_packs[snames[0]]["detection"][tasks[0]].keys())
    det_agg = {}
    for t in tasks:
        det_agg[t] = {}
        for sig in sigs:
            det_agg[t][sig] = {
                m: bootstrap_ci_scenes([scene_packs[s]["detection"][t][sig][m] for s in snames])
                for m in ("auroc", "auprc", "ap_lift", "pos_rate", "p_at_1", "p_at_5", "p_at_10", "fpr_at_95")
            }
    fp_keys = [k for k, v in scene_packs[snames[0]]["fingerprint"].items() if isinstance(v, (int, float)) or v is None]
    fp_agg = {k: bootstrap_ci_scenes([scene_packs[s]["fingerprint"].get(k) for s in snames]) for k in fp_keys}

    sp_sigs = list(scene_packs[snames[0]]["sparsification"].keys())
    sp_agg = {}
    for sig in sp_sigs:
        sp_agg[sig] = {
            "ause": bootstrap_ci_scenes([scene_packs[s]["sparsification"][sig]["ause"] for s in snames]),
            "spearman_rho": bootstrap_ci_scenes([scene_packs[s]["sparsification"][sig]["spearman_rho"] for s in snames]),
            "mean_model_curve": np.mean([scene_packs[s]["sparsification"][sig]["model_curve"] for s in snames if scene_packs[s]["sparsification"][sig]["model_curve"]], axis=0).tolist(),
            "mean_oracle_curve": np.mean([scene_packs[s]["sparsification"][sig]["oracle_curve"] for s in snames if scene_packs[s]["sparsification"][sig]["oracle_curve"]], axis=0).tolist(),
            "fracs": scene_packs[snames[0]]["sparsification"][sig]["fracs"],
        }

    ece_agg, nll_agg = eval_loso_ece_and_nll(scene_packs)
    return {
        "n_scenes": len(snames),
        "scenes": snames,
        "detection": det_agg,
        "loso_ece": ece_agg,
        "fingerprint": fp_agg,
        "sparsification": sp_agg,
        "directional_3d_nll": nll_agg,
    }


def load_pair_model(bb, dev):
    if bb == "mast3r":
        return AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval()
    return AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()


def run_star_ref_view(model, imgpaths, dev, ref_idx=0):
    images = load_images(imgpaths, size=512, verbose=False)
    pairs = [(images[ref_idx], images[j]) for j in range(len(images)) if j != ref_idx]
    out = inference(pairs, model, dev, batch_size=8, verbose=False)
    p1 = out["pred1"]
    pts = [p1["pts3d"][i].detach().float().cpu().numpy() for i in range(len(pairs))]
    cfs = [p1["conf"][i].detach().float().cpu().numpy() for i in range(len(pairs))]
    return np.stack(pts, axis=0), np.stack(cfs, axis=0)


def analyze_dense_scene(domain, bb, pts_stack, conf_stack, gt_depth, rgb0, intr, unit,
                        abs_thr, hall_abs, hall_rel, dev, tool_mask=None, save_npz_path=None):
    """Dense full-image analysis: 16x16 region failure detection, geometric/semantic breakdown, per-view attribution."""
    K, Hs, Ws, _ = pts_stack.shape
    FX, FY, CX, CY = intr
    dm = cv2.resize(gt_depth, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
    rgb_r = cv2.resize(rgb0, (Ws, Hs), interpolation=cv2.INTER_AREA)
    fx, fy = FX * (Ws / float(W0)), FY * (Hs / float(H0))
    cx, cy = CX * (Ws / float(W0)), CY * (Hs / float(H0))
    yy, xx = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing="ij")
    z_lo, z_hi = (5.0, 250.0) if unit == "mm" else (0.05, 8.0)
    valid = (dm > z_lo) & (dm < z_hi)

    # Calibrate global scale using ALL K views' median depth ratio (fixes job5/9 single-view scale bug!)
    med_z_pred = np.median(pts_stack[..., 2], axis=0)
    vm = valid & (med_z_pred > 0.05)
    scale = float(np.median(dm[vm] / med_z_pred[vm])) if vm.any() else 1.0
    pts_scaled = pts_stack * scale

    gt_pts = np.stack([(xx - cx) / fx * dm, (yy - cy) / fy * dm, dm], axis=-1)
    py, px = np.where(valid)
    X = pts_scaled[:, py, px, :].transpose(1, 0, 2).astype(np.float64)
    w = np.maximum(conf_stack[:, py, px].T, 1e-6).astype(np.float64)
    gt = gt_pts[py, px].astype(np.float64)
    rays = gt / (np.linalg.norm(gt, axis=1, keepdims=True) + 1e-12)
    M = len(X)
    mask = np.ones((M, K), dtype=bool)

    dg = run_diag_batched(X, w, mask, dev)
    per_err = np.linalg.norm(X - gt[:, None, :], axis=2)  # [M, K]
    pix_med_err = np.median(per_err, axis=1, keepdims=True)
    fused_err = np.linalg.norm(dg["est"].astype(np.float64) - gt, axis=1)
    scores_2d = build_view_scores(X, w, mask, dg)

    # 1. Per-view-region (16x16 patch) failure detection
    patch = 16
    nph, npw = Hs // patch, Ws // patch
    # Scatter to 2D grids
    err_grid = np.full((K, Hs, Ws), np.nan, dtype=np.float32)
    med_grid = np.full((Hs, Ws), np.nan, dtype=np.float32)
    err_grid[:, py, px] = per_err.T
    med_grid[py, px] = pix_med_err[:, 0]
    score_grids = {}
    for sname, s2d in scores_2d.items():
        g = np.full((K, Hs, Ws), np.nan, dtype=np.float32)
        g[:, py, px] = s2d.T
        score_grids[sname] = g

    reg_y_hall, reg_y_abs = [], []
    reg_scores = {s: [] for s in scores_2d}
    for ph in range(nph):
        y0, y1 = ph * patch, (ph + 1) * patch
        for pw in range(npw):
            x0, x1 = pw * patch, (pw + 1) * patch
            v_patch = valid[y0:y1, x0:x1]
            if v_patch.mean() < 0.5:
                continue
            m_med = float(np.nanmedian(med_grid[y0:y1, x0:x1]))
            for k in range(K):
                ek = float(np.nanmedian(err_grid[k, y0:y1, x0:x1]))
                reg_y_abs.append(int(ek > abs_thr))
                reg_y_hall.append(int((ek > hall_abs) and ((ek - m_med) > hall_rel)))
                for sname in scores_2d:
                    reg_scores[sname].append(float(np.nanmean(score_grids[sname][k, y0:y1, x0:x1])))

    region_det = {
        "region_16x16_halluc": {s: compute_det_metrics(reg_y_hall, reg_scores[s]) for s in scores_2d},
        "region_16x16_abs": {s: compute_det_metrics(reg_y_abs, reg_scores[s]) for s in scores_2d},
        "n_patches_x_views": len(reg_y_hall),
    }

    # 2. Geometric / semantic region breakdown
    dm_clean = np.where(valid, dm, np.median(dm[valid]))
    gx_d = cv2.Sobel(dm_clean.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy_d = cv2.Sobel(dm_clean.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    dgrad = np.sqrt(gx_d ** 2 + gy_d ** 2)

    gray = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx_i = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_i = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    igrad = np.sqrt(gx_i ** 2 + gy_i ** 2)

    hsv = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    dg_v = dgrad[py, px]
    ig_v = igrad[py, px]
    z_v = dm[py, px]
    spec_v = (val[py, px] > 0.85) & (sat[py, px] < 0.25)

    occ_m = dg_v >= np.percentile(dg_v, 90)
    lowtex_m = (ig_v <= np.percentile(ig_v, 25)) & (~occ_m)
    far_m = z_v >= np.percentile(z_v, 80)
    interior_m = (~occ_m) & (~lowtex_m) & (~spec_v)

    regions = {
        "occlusion_edge": occ_m,
        "low_texture": lowtex_m,
        "specular_glare": spec_v,
        "far_depth": far_m,
        "interior_textured": interior_m,
    }
    if tool_mask is not None:
        tm_r = cv2.resize(tool_mask.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
        tm_v = tm_r[py, px]
        regions["surgical_tool"] = tm_v
        regions["soft_tissue"] = ~tm_v

    cos_t = np.abs((dg["v1"].astype(np.float64) * rays).sum(axis=1))
    l1_l2 = dg["lam1_over_lam2"].astype(np.float64)
    supp_p = dg["supp_rate"].astype(np.float64)
    hard_p = (dg["gate_g"] == 0.0).mean(axis=1)
    u_p = dg["u"].mean(axis=1)

    region_breakdown = {}
    for rname, rm in regions.items():
        if rm.sum() < 50:
            continue
        region_breakdown[rname] = {
            "n_pixels": int(rm.sum()),
            "frac_pixels": float(rm.mean()),
            "mean_supp_rate": float(supp_p[rm].mean()),
            "hard_rej_rate": float(hard_p[rm].mean()),
            "mean_u": float(u_p[rm].mean()),
            "med_lam1_over_lam2": float(np.median(l1_l2[rm])),
            "mean_cos_theta": float(cos_t[rm].mean()),
            "med_fused_err": float(np.median(fused_err[rm])),
            "p90_fused_err": float(np.percentile(fused_err[rm], 90)),
            "mean_view_err": float(per_err[rm].mean()),
        }

    # 3. Per-view attribution ranking (which of the K views is worst?)
    view_true_err = per_err.mean(axis=0)
    view_our_u = dg["u"].mean(axis=0)
    view_our_metric = scores_2d["ours_metric_aniso"].mean(axis=0)
    view_our_supp = (1.0 - dg["gate_g"]).mean(axis=0)
    view_cm_res = scores_2d["baseline_cm_res"].mean(axis=0)
    view_inv_c = scores_2d["baseline_raw_inv_conf"].mean(axis=0)

    def view_rank_stats(pred_v):
        rho = float(spearmanr(pred_v, view_true_err).statistic)
        top1_true = int(np.argmax(view_true_err))
        top1_pred = int(np.argmax(pred_v))
        top3_true = set(np.argsort(-view_true_err)[:3].tolist())
        top3_pred = set(np.argsort(-pred_v)[:3].tolist())
        return {
            "spearman_rho": rho,
            "top1_match": int(top1_true == top1_pred),
            "top3_overlap": len(top3_true & top3_pred) / 3.0,
            "worst_true_idx": top1_true,
            "worst_pred_idx": top1_pred,
        }

    view_attr = {
        "ours_metric_aniso": view_rank_stats(view_our_metric),
        "ours_u": view_rank_stats(view_our_u),
        "ours_supp": view_rank_stats(view_our_supp),
        "baseline_cm_res": view_rank_stats(view_cm_res),
        "baseline_inv_conf": view_rank_stats(view_inv_c),
        "per_view_true_err": [float(x) for x in view_true_err],
        "per_view_our_u": [float(x) for x in view_our_u],
    }

    # Save compact spatial maps for figures
    if save_npz_path is not None:
        worst_k = int(np.argmax(view_true_err))
        best_k = int(np.argmin(view_true_err))
        u_map_worst = np.zeros((Hs, Ws), dtype=np.float32)
        e_map_worst = np.zeros((Hs, Ws), dtype=np.float32)
        u_map_best = np.zeros((Hs, Ws), dtype=np.float32)
        e_map_best = np.zeros((Hs, Ws), dtype=np.float32)
        fused_e_map = np.zeros((Hs, Ws), dtype=np.float32)
        aniso_map = np.zeros((Hs, Ws), dtype=np.float32)
        supp_map = np.zeros((Hs, Ws), dtype=np.float32)
        unc_map = np.zeros((Hs, Ws), dtype=np.float32)
        u_map_worst[py, px] = dg["u"][:, worst_k]
        e_map_worst[py, px] = per_err[:, worst_k]
        u_map_best[py, px] = dg["u"][:, best_k]
        e_map_best[py, px] = per_err[:, best_k]
        fused_e_map[py, px] = fused_err
        aniso_map[py, px] = l1_l2
        supp_map[py, px] = supp_p
        unc_map[py, px] = np.sqrt(np.maximum(dg["eigvals"][:, 2], 1e-12))
        np.savez_compressed(
            save_npz_path,
            rgb=rgb_r, valid=valid,
            u_map_worst=u_map_worst, e_map_worst=e_map_worst,
            u_map_best=u_map_best, e_map_best=e_map_best,
            fused_e_map=fused_e_map, aniso_map=aniso_map,
            supp_map=supp_map, unc_map=unc_map,
            worst_k=worst_k, best_k=best_k,
            view_true_err=view_true_err, view_our_u=view_our_u,
            unit=unit,
        )

    return {
        "n_pixels": int(M), "n_views": int(K), "scale": scale, "unit": unit,
        "region_detection": region_det,
        "region_breakdown": region_breakdown,
        "view_attribution": view_attr,
    }


def main():
    t0_all = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job14] Starting Pillar 5 Interpretability v3 on {dev}", flush=True)

    SUMMARY = {"partA_multibackbone": {}, "partB_dense_spatial": {}}
    CSV_ROWS = []

    def flush():
        save_json(f"{OUT_DIR}/summary_job14.json", SUMMARY)
        if CSV_ROWS:
            save_summary_csv(f"{OUT_DIR}/results_job14.csv", CSV_ROWS)

    # =========================================================================
    # PART A: Multi-backbone (MASt3R, DUSt3R, VGGT-1B) x 7-Scenes (s=20) + TUM (7 seqs)
    # =========================================================================
    for bb in ("mast3r", "dust3r", "vggt"):
        print(f"\n[Job14-PartA] === Backbone: {bb} ===", flush=True)
        if bb in ("mast3r", "dust3r"):
            model = load_pair_model(bb, dev)
        else:
            model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()

        # --- A1: TUM RGB-D (all 7 sequences: static, dynamic, low_texture) ---
        tum_packs = {}
        tum_by_reg = defaultdict(dict)
        for seq_name, cam, reg_type, step in J2.SEQUENCES:
            ts = time.time()
            try:
                imgpaths, gtinfo, intr = J2.load_tum_frames(seq_name, cam, step, nfr=J2.NFR)
                if len(imgpaths) < 6:
                    continue
                if bb in ("mast3r", "dust3r"):
                    images = load_images(imgpaths, size=512, verbose=False)
                    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                    out = inference(pairs, model, dev, batch_size=8, verbose=False)
                    built = build_tum_pair_sets_with_rays(out, gtinfo, intr, grid_step=8, max_sets=10000)
                else:
                    imgs = load_and_preprocess_images(imgpaths).to(dev)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(imgs)
                    built = build_vggt_sets_with_rays(pred, gtinfo, intr, vox=0.05, grid_step=6, max_sets=8000)
                if built is None:
                    continue
                X, w, mask, gt, rays, scale = built
                res = analyze_candidate_set(X, w, mask, gt, rays, dev)
                tum_packs[seq_name] = res
                tum_by_reg[reg_type][seq_name] = res
                h = res["detection"]["view_halluc"]
                fp = res["fingerprint"]
                print(
                    f"  [TUM/{bb}/{seq_name} ({reg_type})] M={len(X)} ({time.time()-ts:.1f}s) | "
                    f"halluc pos={h['ours_u']['pos_rate']*100:.1f}% | "
                    f"AP metric_a={h['ours_metric_aniso']['auprc']:.3f} est={h['ours_est_res']['auprc']:.3f} u={h['ours_u']['auprc']:.3f} cm={h['baseline_cm_res']['auprc']:.3f} "
                    f"cm_norm={h['baseline_cm_norm_res']['auprc']:.3f} invc={h['baseline_raw_inv_conf']['auprc']:.3f} | "
                    f"cos={fp['cos_theta_mean']:.3f} l1/l2={fp['lam1_over_lam2_med']:.2f}",
                    flush=True,
                )
            except Exception as ex:
                print(f"  [ERR] TUM/{bb}/{seq_name}: {ex}", flush=True)
                traceback.print_exc()

        SUMMARY["partA_multibackbone"].setdefault("tum_all", {})[bb] = aggregate_group(tum_packs)
        for reg_type, rpacks in tum_by_reg.items():
            SUMMARY["partA_multibackbone"].setdefault(f"tum_{reg_type}", {})[bb] = aggregate_group(rpacks)

        # --- A2: 7-Scenes wide-baseline stride=20 (all 7 scenes) ---
        s7_packs = {}
        for scene in J1.SCENES:
            ts = time.time()
            try:
                seq_dir = f"{DATA_ROOT}/7scenes/{scene}/seq-01"
                frames = [i * 20 for i in range(J1.NFR)]
                imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames]
                imgpaths = [p for p in imgpaths if os.path.exists(p)]
                frames = [int(os.path.basename(p).split("-")[1].split(".")[0]) for p in imgpaths]
                if len(imgpaths) < 6:
                    continue
                if bb in ("mast3r", "dust3r"):
                    images = load_images(imgpaths, size=512, verbose=False)
                    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                    out = inference(pairs, model, dev, batch_size=8, verbose=False)
                    built = build_7scenes_sets_with_rays(out, frames, seq_dir, grid_step=8, max_sets=10000)
                else:
                    gtinfo = {}
                    for idx_f, fi in enumerate(frames):
                        dm_raw, P = J1.load_gt_frame(seq_dir, fi)
                        dm_m = np.where((dm_raw > 0) & (dm_raw != 65535), dm_raw / 1000.0, 0.0)
                        gtinfo[idx_f] = (dm_m, P)
                    imgs = load_and_preprocess_images(imgpaths).to(dev)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(imgs)
                    built = build_vggt_sets_with_rays(pred, gtinfo, (J1.FX, J1.FY, J1.CX, J1.CY), vox=0.05, grid_step=6, max_sets=8000)
                if built is None:
                    continue
                X, w, mask, gt, rays, scale = built
                res = analyze_candidate_set(X, w, mask, gt, rays, dev)
                s7_packs[scene] = res
                h = res["detection"]["view_halluc"]
                fp = res["fingerprint"]
                print(
                    f"  [7Sc/{bb}/{scene}] M={len(X)} ({time.time()-ts:.1f}s) | "
                    f"halluc pos={h['ours_u']['pos_rate']*100:.1f}% | "
                    f"AP metric_a={h['ours_metric_aniso']['auprc']:.3f} est={h['ours_est_res']['auprc']:.3f} u={h['ours_u']['auprc']:.3f} cm={h['baseline_cm_res']['auprc']:.3f} "
                    f"cm_norm={h['baseline_cm_norm_res']['auprc']:.3f} invc={h['baseline_raw_inv_conf']['auprc']:.3f} | "
                    f"cos={fp['cos_theta_mean']:.3f} l1/l2={fp['lam1_over_lam2_med']:.2f}",
                    flush=True,
                )
            except Exception as ex:
                print(f"  [ERR] 7Sc/{bb}/{scene}: {ex}", flush=True)
                traceback.print_exc()

        SUMMARY["partA_multibackbone"].setdefault("7scenes_s20", {})[bb] = aggregate_group(s7_packs)

        # Record CSV rows for Part A
        for grp in ("tum_all", "tum_static", "tum_dynamic", "tum_low_texture", "7scenes_s20"):
            gdata = SUMMARY["partA_multibackbone"].get(grp, {}).get(bb, {})
            if not gdata or "detection" not in gdata:
                continue
            for tname, td in gdata["detection"].items():
                for sname, sd in td.items():
                    row = {"part": "A", "group": grp, "backbone": bb, "task": tname, "signal": sname}
                    for m in ("auroc", "auprc", "ap_lift", "pos_rate", "p_at_1", "p_at_5", "p_at_10", "fpr_at_95"):
                        row[m] = sd[m]["mean"]
                        row[f"{m}_lo"] = sd[m]["ci_lo"]
                        row[f"{m}_hi"] = sd[m]["ci_hi"]
                    ece_d = gdata.get("loso_ece", {}).get(tname, {}).get(sname, {})
                    row["loso_ece"] = ece_d.get("mean")
                    row["loso_ece_lo"] = ece_d.get("ci_lo")
                    row["loso_ece_hi"] = ece_d.get("ci_hi")
                    CSV_ROWS.append(row)

        # =====================================================================
        # PART B: Dense Full-Image Spatial & 16x16 Region Attribution (MASt3R + DUSt3R)
        # =====================================================================
        if bb in ("mast3r", "dust3r"):
            print(f"\n[Job14-PartB] === Dense Spatial & Region Attribution: {bb} ===", flush=True)
            SUMMARY["partB_dense_spatial"][bb] = {}

            # B1: TUM dense scenes
            tum_dense = [
                ("tum_dynamic_walking_xyz", "rgbd_dataset_freiburg3_walking_xyz", (535.4, 539.2, 320.1, 247.6), 20, True),
                ("tum_dynamic_walking_halfsphere", "rgbd_dataset_freiburg3_walking_halfsphere", (535.4, 539.2, 320.1, 247.6), 25, False),
                ("tum_lowtex_nostruct_far", "rgbd_dataset_freiburg3_nostructure_notexture_far", (535.4, 539.2, 320.1, 247.6), 15, True),
            ]
            for dname, seq, intr, step, do_npz in tum_dense:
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
                    rgb0 = np.array(Image.open(imgpaths[0]))
                    pts, cfs = run_star_ref_view(model, imgpaths, dev, ref_idx=0)
                    npz_p = f"{OUT_DIR}/spatial_{bb}_{dname}.npz" if (do_npz and bb == "mast3r") else None
                    res = analyze_dense_scene(dname, bb, pts, cfs, gt_d, rgb0, intr, "m", 0.25, 0.15, 0.10, dev, save_npz_path=npz_p)
                    SUMMARY["partB_dense_spatial"][bb][dname] = res
                    rh = res["region_detection"]["region_16x16_halluc"]
                    print(
                        f"  [Dense/{bb}/{dname}] 16x16 halluc pos={rh['ours_u']['pos_rate']*100:.1f}% | "
                        f"AUC ours_u={rh['ours_u']['auroc']:.3f} AP={rh['ours_u']['auprc']:.3f} P@10%={rh['ours_u']['p_at_10']:.3f} | "
                        f"view_rank rho={res['view_attribution']['ours_u']['spearman_rho']:.3f}",
                        flush=True,
                    )
                except Exception as ex:
                    print(f"  [ERR] Dense/{bb}/{dname}: {ex}", flush=True)
                    traceback.print_exc()

            # B2: 7-Scenes dense scenes
            for scene, do_npz in (("stairs", True), ("chess", False)):
                dname = f"7scenes_{scene}_s20"
                try:
                    seq_dir = f"{DATA_ROOT}/7scenes/{scene}/seq-01"
                    frames = [i * 20 for i in range(16)]
                    imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames if os.path.exists(f"{seq_dir}/frame-{fi:06d}.color.png")]
                    dm_raw = np.array(Image.open(f"{seq_dir}/frame-{frames[0]:06d}.depth.png")).astype(np.float64)
                    gt_d = np.where((dm_raw > 0) & (dm_raw != 65535), dm_raw / 1000.0, 0.0)
                    rgb0 = np.array(Image.open(imgpaths[0]))
                    pts, cfs = run_star_ref_view(model, imgpaths, dev, ref_idx=0)
                    npz_p = f"{OUT_DIR}/spatial_{bb}_{dname}.npz" if (do_npz and bb == "mast3r") else None
                    res = analyze_dense_scene(dname, bb, pts, cfs, gt_d, rgb0, (585.0, 585.0, 320.0, 240.0), "m", 0.25, 0.15, 0.10, dev, save_npz_path=npz_p)
                    SUMMARY["partB_dense_spatial"][bb][dname] = res
                    rh = res["region_detection"]["region_16x16_halluc"]
                    print(
                        f"  [Dense/{bb}/{dname}] 16x16 halluc pos={rh['ours_u']['pos_rate']*100:.1f}% | "
                        f"AUC ours_u={rh['ours_u']['auroc']:.3f} AP={rh['ours_u']['auprc']:.3f} P@10%={rh['ours_u']['p_at_10']:.3f} | "
                        f"view_rank rho={res['view_attribution']['ours_u']['spearman_rho']:.3f}",
                        flush=True,
                    )
                except Exception as ex:
                    print(f"  [ERR] Dense/{bb}/{dname}: {ex}", flush=True)
                    traceback.print_exc()

            # B3: EndoNeRF surgical endoscopy dense scenes (with GT tool masks!)
            for seq, do_npz in (("cutting_tissues_twice", True), ("pulling_soft_tissues", False)):
                dname = f"endonerf_{seq}"
                try:
                    sdir = f"{DATA_ROOT}/endonerf/{seq}"
                    imgs_all = sorted(glob.glob(f"{sdir}/images/*.png"))
                    deps_all = sorted(glob.glob(f"{sdir}/depth/*.png"))
                    masks_all = sorted(glob.glob(f"{sdir}/gt_masks/*.png")) or sorted(glob.glob(f"{sdir}/masks/*.png"))
                    step = max(1, len(imgs_all) // 16)
                    sel_idx = list(range(0, len(imgs_all), step))[:16]
                    imgpaths = [imgs_all[i] for i in sel_idx]
                    gt_d = np.array(Image.open(deps_all[sel_idx[0]])).astype(np.float64)
                    # EndoNeRF depth PNGs are in mm (check range)
                    if gt_d.max() > 1000.0:
                        gt_d = gt_d / 100.0
                    rgb0 = np.array(Image.open(imgpaths[0]))
                    tm0 = None
                    if masks_all and sel_idx[0] < len(masks_all):
                        tm_raw = np.array(Image.open(masks_all[sel_idx[0]]))
                        if tm_raw.ndim == 3:
                            tm_raw = tm_raw[..., 0]
                        # In EndoNeRF, check whether tool is >0 or ==0 (tool is minority class <40%)
                        tm0 = (tm_raw > 0) if (tm_raw > 0).mean() < 0.5 else (tm_raw == 0)
                    pb = np.load(f"{sdir}/poses_bounds.npy")
                    H_e, W_e, focal_e = pb[0, 12], pb[0, 13], pb[0, 14]
                    intr_e = (float(focal_e), float(focal_e), float(W_e) / 2.0, float(H_e) / 2.0)
                    pts, cfs = run_star_ref_view(model, imgpaths, dev, ref_idx=0)
                    npz_p = f"{OUT_DIR}/spatial_{bb}_{dname}.npz" if (do_npz and bb == "mast3r") else None
                    res = analyze_dense_scene(dname, bb, pts, cfs, gt_d, rgb0, intr_e, "mm", 5.0, 4.0, 2.5, dev, tool_mask=tm0, save_npz_path=npz_p)
                    SUMMARY["partB_dense_spatial"][bb][dname] = res
                    rh = res["region_detection"]["region_16x16_halluc"]
                    print(
                        f"  [Dense/{bb}/{dname}] 16x16 halluc pos={rh['ours_u']['pos_rate']*100:.1f}% | "
                        f"AUC ours_u={rh['ours_u']['auroc']:.3f} AP={rh['ours_u']['auprc']:.3f} P@10%={rh['ours_u']['p_at_10']:.3f} | "
                        f"view_rank rho={res['view_attribution']['ours_u']['spearman_rho']:.3f}",
                        flush=True,
                    )
                except Exception as ex:
                    print(f"  [ERR] Dense/{bb}/{dname}: {ex}", flush=True)
                    traceback.print_exc()

        del model
        torch.cuda.empty_cache()
        flush()

    SUMMARY["_runtime_s"] = round(time.time() - t0_all, 1)
    flush()
    print(f"\n[Job14] DONE in {SUMMARY['_runtime_s']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
