import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 15B: Straw3D-Freshness 4D Biological Post-Harvest Senescence & Longitudinal Phenotyping.

Evaluates MASt3R (metric), DUSt3R, and VGGT-1B on 41 real biological strawberry specimens
tracked longitudinally over 3 consecutive storage days (123 scans across Fresh, Decaying, Rotten)
with ground-truth cobot 3D laser scans (3DModel.obj) and daily gravimetric weights (grams).

Outputs:
  - 3D biological specimen reconstruction accuracy (point-to-GT-mesh distance: mean, median, P90, P95,
    gross outlier > 5% berry diameter), using one method-agnostic ICP alignment per scan.
  - Downstream biological phenotyping traits: 3D surface roughness/wrinkling, 3D sphericity / A*V^(-2/3),
    metric 3D convex-hull volume (MASt3R), and surface-to-volume ratio (A/V).
  - Biological finding tests:
      (1) Longitudinal Day 1 -> Day 3 senescence dynamics (n=41 paired berries, Wilcoxon p & Cohen's d)
      (2) Correlation with ground-truth cobot 3D scan traits and gravimetric weight loss (grams)
      (3) Fresh vs Rotten biological stage separation (Mann-Whitney p & AUROC).
"""
import os
import sys
import csv
import glob
import time
import zipfile
import collections
import traceback
import xml.etree.ElementTree as ET
import numpy as np
import torch
import cv2
import trimesh
from scipy import stats
from scipy.spatial import cKDTree, ConvexHull

BASE = HLTGEO_ROOT
add_external_paths()

import mast3r.utils.path_to_dust3r  # noqa
from mast3r.model import AsymmetricMASt3R
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.inference import inference
from dust3r.utils.image import load_images
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

from hltgeo.round2_common import JOB7_METHODS, NEW_METHODS, run_methods, save_json, save_summary_csv, safe_auc
from hltgeo.exp_common import compute_metrics

STRAW_BASE = f"{DATA_ROOT}/bio_job15/straw3d/extracted/straw3D_fresh"
OUT_DIR = f"{RESULTS_ROOT}/job15"
os.makedirs(OUT_DIR, exist_ok=True)
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

GRID_STEP = 4
N_PARTNERS = 9


def load_pair_model(bb, dev):
    if bb == "mast3r":
        return AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval()
    return AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()


def load_straw3d_metadata():
    """Load all 41 longitudinally tracked berries (all 3 days = 123 scans) with weights & views."""
    # Parse weights from xlsx sheet4
    weights = {}
    with zipfile.ZipFile(f"{STRAW_BASE}/tables/strawberry_data_tables.xlsx") as z:
        root = ET.fromstring(z.read("xl/worksheets/sheet4.xml"))
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        for i, row in enumerate(root.iter(f"{ns}row")):
            if i == 0:
                continue
            vals = []
            for c in row.findall(f"{ns}c"):
                t = c.attrib.get("t")
                if t == "inlineStr":
                    vals.append("".join(x.text or "" for x in c.iter(f"{ns}t")))
                else:
                    v = c.find(f"{ns}v")
                    vals.append("" if v is None else v.text)
            if len(vals) >= 6:
                weights[vals[0]] = float(vals[5])

    # Parse manifest.csv
    by_sample = collections.defaultdict(list)
    sample_info = {}
    berry_days = collections.defaultdict(set)
    for r in csv.DictReader(open(f"{STRAW_BASE}/tables/manifest.csv")):
        sid = f"sample_{r['sample']}"
        by_sample[sid].append(r)
        berry = int(r["berry"])
        day = int(r["day"])
        berry_days[berry].add(day)
        sample_info[sid] = {
            "sample": sid,
            "berry": berry,
            "day": day,
            "category": r["category"],
            "split": r["split"],
            "mesh_path": f"{STRAW_BASE}/{r['mesh_folder']}/3DModel.obj",
            "weight_g": weights.get(sid, float("nan")),
        }

    # Keep only berries with all 3 days (n=41 -> 123 scans)
    full_berries = sorted([b for b, ds in berry_days.items() if len(ds) == 3])
    scans = []
    for sid, info in sorted(sample_info.items(), key=lambda kv: (kv[1]["berry"], kv[1]["day"])):
        if info["berry"] not in full_berries:
            continue
        views = by_sample[sid]
        # Rank views by circular angular distance to (0, 0, 0)
        def ang_dist(r):
            d = 0.0
            for k in ("roll_deg", "pitch_deg", "yaw_deg"):
                a = abs(float(r[k])) % 360.0
                a = min(a, 360.0 - a)
                d += a * a
            return d
        views_sorted = sorted(views, key=ang_dist)
        ref_path = f"{STRAW_BASE}/{views_sorted[0]['image_path']}"
        partner_paths = [f"{STRAW_BASE}/{v['image_path']}" for v in views_sorted[1:1 + N_PARTNERS]]
        info["ref_path"] = ref_path
        info["partner_paths"] = partner_paths
        scans.append(info)
    return scans, full_berries


def predict_candidates_pair(bb, model, ref_path, partner_paths, dev):
    imgs = load_images([ref_path] + partner_paths, size=512, verbose=False)
    pairs = [(imgs[0], imgs[k]) for k in range(1, len(imgs))]
    out = inference(pairs, model, dev, batch_size=8, verbose=False)
    pts = out["pred1"]["pts3d"].detach().float().cpu().numpy()
    conf = out["pred1"]["conf"].detach().float().cpu().numpy()
    if bb == "dust3r":
        conf = np.log1p(np.maximum(conf, 0.0))
    return np.transpose(pts, (1, 2, 0, 3)), np.transpose(conf, (1, 2, 0))


def predict_candidates_vggt(model, ref_path, partner_paths, dev):
    n = len(partner_paths)
    pts_list, conf_list = [], []
    for k in range(n):
        sub = [ref_path, partner_paths[k], partner_paths[(k + 1) % n]]
        inp = load_and_preprocess_images(sub).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(inp)
        wp = pred["world_points"][0, 0].detach().float().cpu().numpy()
        wc = pred["world_points_conf"][0, 0].detach().float().cpu().numpy()
        pts_list.append(wp)
        conf_list.append(np.maximum(wc, 1e-6))
    return np.stack(pts_list, axis=2), np.stack(conf_list, axis=2)


def umeyama_sim3(src, dst):
    """Find s, R, t minimizing ||s * R @ src.T + t - dst.T||^2."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    var_s = np.mean(np.sum(sc ** 2, axis=1))
    if var_s < 1e-12:
        return 1.0, np.eye(3), mu_d - mu_s
    cov = (dc.T @ sc) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / var_s)
    s = max(s, 1e-6)
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def fit_reference_icp_sim3(src_pts, gt_pts, n_iter=15):
    """Method-agnostic trimmed Sim(3) ICP aligning src_pts -> gt_pts (returns s, R, t)."""
    # Initialize by centroid + median radial scale (robust to outliers)
    c_s = np.median(src_pts, axis=0)
    c_g = np.median(gt_pts, axis=0)
    r_s = np.median(np.linalg.norm(src_pts - c_s, axis=1))
    r_g = np.median(np.linalg.norm(gt_pts - c_g, axis=1))
    s = float(r_g / max(r_s, 1e-8))
    R = np.eye(3)
    t = c_g - s * c_s

    tree = cKDTree(gt_pts)
    sub_idx = np.linspace(0, len(src_pts) - 1, min(len(src_pts), 1200)).astype(int)
    src_sub = src_pts[sub_idx]

    for _ in range(n_iter):
        cur = (s * (src_sub @ R.T)) + t
        dists, nn = tree.query(cur, k=1)
        thr = np.percentile(dists, 75)
        inl = dists <= max(thr, 1e-8)
        if inl.sum() < 20:
            break
        s, R, t = umeyama_sim3(src_sub[inl], gt_pts[nn[inl]])
    return s, R, t


def compute_bio_traits(pts):
    """Compute biological 3D morphometric traits directly from a reconstructed foreground berry point cloud:
      - roughness_med / roughness_p90: local k=15 tangent-plane residual normalized by berry diameter
        (measures epidermal wrinkling / turgor loss during biological senescence)
      - hull_vol: 3D convex hull volume
      - hull_area: 3D convex hull surface area
      - av_ratio: hull_area / hull_vol (surface-to-volume ratio, biophysical desiccation index)
      - sphericity: pi^(1/3) * (6*V)^(2/3) / A (dimensionless compactness)
    """
    n = len(pts)
    if n < 30:
        return {k: float("nan") for k in ("roughness_med", "roughness_p90", "hull_vol", "hull_area", "av_ratio", "sphericity", "diam")}
    # Robust diameter (P95 - P05 along principal axes)
    diam = float(np.linalg.norm(np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0)))
    diam = max(diam, 1e-8)

    # Local tangent-plane roughness on up to 600 points
    sub = pts[np.linspace(0, n - 1, min(n, 600)).astype(int)]
    tree = cKDTree(pts)
    _, idxs = tree.query(sub, k=min(16, n))
    resids = []
    for i in range(len(sub)):
        nbrs = pts[idxs[i]]
        c = nbrs.mean(axis=0)
        Z = nbrs - c
        cov = Z.T @ Z
        evals, evecs = np.linalg.eigh(cov)
        normal = evecs[:, 0]
        r = abs(float(np.dot(sub[i] - c, normal))) / diam
        resids.append(r)
    resids = np.array(resids)

    try:
        hull = ConvexHull(pts)
        vol = float(hull.volume)
        area = float(hull.area)
        av = float(area / max(vol, 1e-12))
        sph = float((np.pi ** (1.0 / 3.0)) * ((6.0 * vol) ** (2.0 / 3.0)) / max(area, 1e-12))
    except Exception:
        vol, area, av, sph = float("nan"), float("nan"), float("nan"), float("nan")

    return {
        "roughness_med": float(np.median(resids)),
        "roughness_p90": float(np.percentile(resids, 90)),
        "hull_vol": vol,
        "hull_area": area,
        "av_ratio": av,
        "sphericity": sph,
        "diam": diam,
    }


def main():
    t_start = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans, full_berries = load_straw3d_metadata()
    print(f"Straw3D-Freshness: {len(scans)} scans across {len(full_berries)} longitudinally tracked berries (Days 1-3)", flush=True)

    # Pre-load GT mesh surface samples & GT biological traits once
    gt_cache = {}
    for sc in scans:
        mesh = trimesh.load(sc["mesh_path"], force="mesh")
        gt_pts, _ = trimesh.sample.sample_surface(mesh, 4000, seed=42)
        gt_pts = gt_pts.astype(np.float64)
        gt_diam = float(np.linalg.norm(mesh.extents))
        gt_traits = compute_bio_traits(gt_pts)
        gt_cache[sc["sample"]] = {"pts": gt_pts, "diam": gt_diam, "traits": gt_traits}
    print(f"Loaded {len(gt_cache)} GT 3D scans in {time.time()-t_start:.1f}s", flush=True)

    ALL = {"meta": {"n_scans": len(scans), "n_berries": len(full_berries), "n_partners": N_PARTNERS}, "backbones": {}}
    ROWS = []

    for bb in ("mast3r", "dust3r", "vggt"):
        print(f"\n========== STRAW3D BACKBONE: {bb} ==========", flush=True)
        if bb == "vggt":
            model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
        else:
            model = load_pair_model(bb, dev)

        bb_res = {"scans": [], "pooled_3d": {}, "bio_findings": {}, "win_summary": {}}
        pooled_err = {m: [] for m in JOB7_METHODS}
        scan_recs_by_m = {m: [] for m in JOB7_METHODS}

        for idx_s, sc in enumerate(scans):
            try:
                if bb == "vggt":
                    pts_hw, conf_hw = predict_candidates_vggt(model, sc["ref_path"], sc["partner_paths"], dev)
                else:
                    pts_hw, conf_hw = predict_candidates_pair(bb, model, sc["ref_path"], sc["partner_paths"], dev)
                Hp, Wp, Nv, _ = pts_hw.shape
                rgb = cv2.imread(sc["ref_path"])
                rgb_r = cv2.resize(rgb, (Wp, Hp), interpolation=cv2.INTER_AREA)
                # Foreground strawberry mask (white background is [255,255,255])
                fg_hw = np.any(rgb_r < 245, axis=2)

                ys = np.arange(0, Hp, GRID_STEP)
                xs = np.arange(0, Wp, GRID_STEP)
                pts_g = pts_hw[np.ix_(ys, xs)]
                conf_g = conf_hw[np.ix_(ys, xs)]
                fg_g = fg_hw[np.ix_(ys, xs)]
                if fg_g.sum() < 80:
                    continue

                X_flat = pts_g[fg_g]
                w_flat = np.maximum(conf_g[fg_g], 1e-6)
                mask_flat = np.ones(w_flat.shape, dtype=bool)

                preds = run_methods(X_flat, w_flat, mask_flat, JOB7_METHODS, device=dev)

                # Method-agnostic Sim(3) ICP alignment using raw candidate median -> GT mesh surface
                gt_info = gt_cache[sc["sample"]]
                gt_pts = gt_info["pts"]
                gt_diam = gt_info["diam"]
                gt_tree = cKDTree(gt_pts)
                raw_med = np.median(X_flat, axis=1)
                s_icp, R_icp, t_icp = fit_reference_icp_sim3(raw_med, gt_pts, n_iter=15)

                srec = {
                    "sample": sc["sample"], "berry": sc["berry"], "day": sc["day"],
                    "category": sc["category"], "weight_g": sc["weight_g"],
                    "gt_diam": gt_diam, "gt_traits": gt_info["traits"], "methods": {},
                }
                for m in JOB7_METHODS:
                    p_raw = preds[m].astype(np.float64)
                    # Aligned 3D point-to-GT-mesh distance (normalized by GT berry diameter -> dimensionless % error, plus raw units)
                    p_al = (s_icp * (p_raw @ R_icp.T)) + t_icp
                    dists, _ = gt_tree.query(p_al, k=1)
                    d_norm = dists / max(gt_diam, 1e-8)  # fraction of berry diameter
                    met = compute_metrics(d_norm)
                    met["gross_5pct"] = float((d_norm > 0.05).mean())
                    met["gross_10pct"] = float((d_norm > 0.10).mean())
                    # Downstream biological traits on aligned point cloud (and raw scale-free traits)
                    traits = compute_bio_traits(p_al)
                    # Also raw metric volume for MASt3R
                    try:
                        traits["raw_hull_vol"] = float(ConvexHull(p_raw).volume)
                    except Exception:
                        traits["raw_hull_vol"] = float("nan")
                    met.update(traits)
                    srec["methods"][m] = met
                    pooled_err[m].append(d_norm)
                    scan_recs_by_m[m].append({**sc, "gt_traits": gt_info["traits"], **met})
                    ROWS.append({
                        "dataset": "straw3d", "backbone": bb, "sample": sc["sample"],
                        "berry": sc["berry"], "day": sc["day"], "category": sc["category"],
                        "weight_g": sc["weight_g"], "method": m, **met
                    })
                bb_res["scans"].append(srec)
            except Exception as ex:
                print(f"  [ERR] {bb} {sc['sample']}: {ex}", flush=True)
                traceback.print_exc()
            if (idx_s + 1) % 30 == 0 or (idx_s + 1) == len(scans):
                print(f"  [{bb}] processed {idx_s+1}/{len(scans)} scans ({time.time()-t_start:.1f}s)", flush=True)

        # Pooled 3D accuracy
        for m in JOB7_METHODS:
            if pooled_err[m]:
                e = np.concatenate(pooled_err[m])
                met = compute_metrics(e)
                met["gross_5pct"] = float((e > 0.05).mean())
                met["gross_10pct"] = float((e > 0.10).mean())
                bb_res["pooled_3d"][m] = met
                ROWS.append({
                    "dataset": "straw3d", "backbone": bb, "sample": "POOLED",
                    "berry": -1, "day": -1, "category": "ALL", "weight_g": float("nan"),
                    "method": m, **met
                })

        # Biological finding evaluation per method
        for m in JOB7_METHODS:
            recs = scan_recs_by_m[m]
            if len(recs) < 20:
                continue
            by_b = collections.defaultdict(dict)
            for r in recs:
                by_b[r["berry"]][r["day"]] = r

            # 1. Trait recovery fidelity vs GT 3D cobot scan
            gt_v = np.array([r["gt_traits"]["hull_vol"] for r in recs])
            pr_v = np.array([r["hull_vol"] for r in recs])
            gt_av = np.array([r["gt_traits"]["av_ratio"] for r in recs])
            pr_av = np.array([r["av_ratio"] for r in recs])
            gt_rg = np.array([r["gt_traits"]["roughness_med"] for r in recs])
            pr_rg = np.array([r["roughness_med"] for r in recs])

            def corr_mae(a, b):
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 10:
                    return {"r": float("nan"), "rho": float("nan"), "mae": float("nan"), "rel_mae": float("nan")}
                return {
                    "r": float(stats.pearsonr(a[ok], b[ok]).statistic),
                    "rho": float(stats.spearmanr(a[ok], b[ok]).statistic),
                    "mae": float(np.mean(np.abs(a[ok] - b[ok]))),
                    "rel_mae": float(np.mean(np.abs(a[ok] - b[ok]) / (np.abs(b[ok]) + 1e-12))),
                }

            # 2. Longitudinal Day 1 -> Day 3 paired senescence dynamics (n=41 berries)
            d1_v, d3_v, d1_av, d3_av, d1_rg, d3_rg, d1_w, d3_w = [], [], [], [], [], [], [], []
            d1_rv, d3_rv = [], []
            for b, dm in by_b.items():
                if 1 in dm and 3 in dm:
                    r1, r3 = dm[1], dm[3]
                    if np.isfinite(r1["hull_vol"]) and np.isfinite(r3["hull_vol"]):
                        d1_v.append(r1["hull_vol"]); d3_v.append(r3["hull_vol"])
                        d1_av.append(r1["av_ratio"]); d3_av.append(r3["av_ratio"])
                        d1_rg.append(r1["roughness_med"]); d3_rg.append(r3["roughness_med"])
                        d1_w.append(r1["weight_g"]); d3_w.append(r3["weight_g"])
                        d1_rv.append(r1["raw_hull_vol"]); d3_rv.append(r3["raw_hull_vol"])

            def paired_test(a, b):
                a, b = np.array(a), np.array(b)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 10:
                    return {"n": 0, "pct_change": float("nan"), "wilcoxon_p": 1.0, "cohen_d": float("nan")}
                diff = b[ok] - a[ok]
                sd = np.std(diff, ddof=1)
                try:
                    p = float(stats.wilcoxon(a[ok], b[ok]).pvalue)
                except Exception:
                    p = 1.0
                return {
                    "n": int(ok.sum()),
                    "pct_change": float(np.mean(diff / (np.abs(a[ok]) + 1e-12)) * 100.0),
                    "wilcoxon_p": p,
                    "cohen_d": float(np.mean(diff) / max(sd, 1e-12)),
                }

            # 3. Fresh vs Rotten biological stage separation
            fr_rg = [r["roughness_med"] for r in recs if r["category"] == "fresh" and np.isfinite(r["roughness_med"])]
            ro_rg = [r["roughness_med"] for r in recs if r["category"] == "rotten" and np.isfinite(r["roughness_med"])]
            fr_av = [r["av_ratio"] for r in recs if r["category"] == "fresh" and np.isfinite(r["av_ratio"])]
            ro_av = [r["av_ratio"] for r in recs if r["category"] == "rotten" and np.isfinite(r["av_ratio"])]
            def sep_test(a, b):
                if len(a) < 5 or len(b) < 5:
                    return {"mw_p": 1.0, "auroc": float("nan")}
                p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
                y = np.array([0] * len(a) + [1] * len(b))
                s = np.array(a + b)
                r1 = safe_auc(y, s)
                r2 = safe_auc(y, -s)
                a1 = r1["auroc"] if isinstance(r1, dict) and r1.get("auroc") is not None else float("nan")
                a2 = r2["auroc"] if isinstance(r2, dict) and r2.get("auroc") is not None else float("nan")
                auc = float(np.nanmax([a1, a2])) if (np.isfinite(a1) or np.isfinite(a2)) else float("nan")
                return {"mw_p": p, "auroc": auc}

            # 4. Gravimetric weight correlation (absolute & Day 1->3 relative loss)
            w_all = np.array([r["weight_g"] for r in recs], dtype=np.float64)
            d1_v_arr, d3_v_arr = np.array(d1_v, dtype=np.float64), np.array(d3_v, dtype=np.float64)
            d1_w_arr, d3_w_arr = np.array(d1_w, dtype=np.float64), np.array(d3_w, dtype=np.float64)
            dv_pct = (d1_v_arr - d3_v_arr) / (np.abs(d1_v_arr) + 1e-12) * 100.0
            dw_pct = (d1_w_arr - d3_w_arr) / (np.abs(d1_w_arr) + 1e-12) * 100.0

            bb_res["bio_findings"][m] = {
                "vol_vs_gt": corr_mae(pr_v, gt_v),
                "av_vs_gt": corr_mae(pr_av, gt_av),
                "rough_vs_gt": corr_mae(pr_rg, gt_rg),
                "vol_vs_weight": corr_mae(pr_v, w_all),
                "vol_loss_vs_weight_loss": corr_mae(dv_pct, dw_pct),
                "longit_vol_d1_d3": paired_test(d1_v, d3_v),
                "longit_rawvol_d1_d3": paired_test(d1_rv, d3_rv),
                "longit_av_d1_d3": paired_test(d1_av, d3_av),
                "longit_rough_d1_d3": paired_test(d1_rg, d3_rg),
                "longit_weight_d1_d3": paired_test(d1_w, d3_w),
                "fresh_vs_rotten_rough": sep_test(fr_rg, ro_rg),
                "fresh_vs_rotten_av": sep_test(fr_av, ro_av),
            }

        # Scan-level win counts across 123 scans
        win_sum = {}
        for ours in NEW_METHODS:
            win_sum[ours] = {}
            for base_m in ("coord_median", "conf_mean", "wgm", "huber", "ransac"):
                for k_met in ("mean", "median", "p90", "p95", "gross_5pct"):
                    a = np.array([r[k_met] for r in scan_recs_by_m[ours]])
                    b = np.array([r[k_met] for r in scan_recs_by_m[base_m]])
                    ok = np.isfinite(a) & np.isfinite(b)
                    if ok.sum() >= 10:
                        wins = int((a[ok] < b[ok]).sum())
                        try:
                            pval = float(stats.wilcoxon(a[ok], b[ok]).pvalue)
                        except Exception:
                            pval = 1.0
                        win_sum[ours][f"vs_{base_m}_{k_met}"] = {
                            "wins": wins, "n": int(ok.sum()),
                            "ours_mean": float(a[ok].mean()), "base_mean": float(b[ok].mean()),
                            "wilcoxon_p": pval,
                        }
        bb_res["win_summary"] = win_sum
        ALL["backbones"][bb] = bb_res

        print(f"\n>>> [{bb}] STRAW3D POOLED (n_scans={len(bb_res['scans'])}):", flush=True)
        for m in ("conf_mean", "coord_median", "wgm", "huber", "ransac", "aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean", "aniso_mcd_ft_wgm"):
            if m in bb_res["pooled_3d"]:
                pm = bb_res["pooled_3d"][m]
                bf = bb_res["bio_findings"][m]
                print(f"  {m:22s}: mean={pm['mean']:.4f} med={pm['median']:.4f} p90={pm['p90']:.4f} p95={pm['p95']:.4f} >5%={pm['gross_5pct']*100:.2f}% | "
                      f"vol_r={bf['vol_vs_gt']['r']:.3f} vol_relMAE={bf['vol_vs_gt']['rel_mae']*100:.1f}% | "
                      f"d1->d3_vol={bf['longit_vol_d1_d3']['pct_change']:.1f}% (p={bf['longit_vol_d1_d3']['wilcoxon_p']:.2e}) | "
                      f"FvsR_AV_auc={bf['fresh_vs_rotten_av']['auroc']:.3f}", flush=True)

        save_json(f"{OUT_DIR}/summary_job15b_straw3d.json", ALL)
        save_summary_csv(f"{OUT_DIR}/results_job15b_straw3d.csv", ROWS)
        del model
        torch.cuda.empty_cache()

    print(f"\n=== Job 15B Straw3D DONE in {time.time()-t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
