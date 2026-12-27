import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 10: downstream estimated-pose 3D reconstruction benchmark for the strict 50%-core anisotropic
Mahalanobis estimators (aniso_mcd_*), following the exact job3 pipeline (run_job3_downstream_recon.py).

Why this job exists: job7 part3 (downstream) crashed before evaluating anything because it iterated over
J3.TASKS, but TASKS is a local variable inside run_job3_downstream_recon.main(), not a module attribute
(AttributeError: module 'run_job3_downstream_recon' has no attribute 'TASKS').

MASt3R / DUSt3R: identical to job3 -- 10 frames, estimated global poses from pairwise pointmaps (no GT pose
lifting), per-pixel cross-view candidate sets in the estimated world frame, grid step 8, <=10000 sets
(RandomState(42)), attacks on the first 4000 sets with seed 11, evaluation via
J3.eval_reconstruction_and_pose (Sim(3) RANSAC-Umeyama alignment, KD-tree accuracy/completeness/Chamfer,
F-score@5/10cm, ATE RMSE).

VGGT-1B: VGGT is not pairwise, so candidate sets are built without GT poses as follows: VGGT predicts one
world point per pixel per view in a shared frame; for each reference view a and sampled pixel, the other
views' predictions of the same surface point are gathered by projecting VGGT's own world point into the
other views with VGGT's predicted cameras (pose_enc), with a relative-depth consistency check (10%).
Evaluation is the same J3.eval_reconstruction_and_pose. VGGT numbers are therefore NOT apples-to-apples
with the pairwise backbones (different candidate construction), only across methods within VGGT.
"""
import os
import sys
import time
import traceback
import numpy as np
import torch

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

from experiments import run_job3_downstream_recon as J3
from experiments import run_job7_aniso_mcd_real as J7
from hltgeo.round2_common import NEW_METHODS, run_methods, save_json, save_summary_csv, set_large_fonts, save_fig
from hltgeo.exp_common import apply_contamination

OUT_DIR = f"{RESULTS_ROOT}/job10"
os.makedirs(OUT_DIR, exist_ok=True)
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

# job3 TASKS is local to main(); define the same list here, plus the TUM low-texture sequence.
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
    ("tum", "rgbd_dataset_freiburg3_nostructure_notexture_far"),
]
BACKBONES = ("mast3r", "dust3r", "vggt")
REGIMES = ("natural", "adv_20", "adv_40", "adv_unbounded_1e6")
OURS = list(NEW_METHODS.keys())
BASELINES = ["tc_gwgm", "ft_mean", "core_ft_mean", "coord_median", "huber", "wgm", "unweighted_gm",
             "conf_mean", "gwgm_orig", "cgm_orig"]
METHODS = BASELINES + OURS
KEYS = ["chamfer", "acc_mean", "comp_mean", "median", "p90", "p99", "max_err", "fscore_5cm", "fscore_10cm", "ate_rmse"]
HIGHER_BETTER = {"fscore_5cm", "fscore_10cm"}

ALL = {"_protocol": {
    "pairwise": "exact job3 estimated-pose pipeline (J3.load_scene_data nfr=10, J7.build_downstream_sets = job3 construction)",
    "vggt": "VGGT predicted cameras + world points, cross-view reprojection association, no GT poses; comparable across methods within VGGT only",
    "attacks": "natural: all sets (<=10000); attacks: first min(len,4000) sets, apply_contamination seed 11 (as job3)",
    "methods": METHODS,
}}
ROWS = []


def flush():
    save_json(f"{OUT_DIR}/summary_job10.json", ALL)
    save_summary_csv(f"{OUT_DIR}/results_job10.csv", ROWS)


def load_model(bb, dev):
    if bb == "mast3r":
        return AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval()
    if bb == "dust3r":
        return AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()
    return VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()


def build_pairwise(model, dev, imgpaths, gt_depths, gt_poses, intr):
    images = load_images(imgpaths, size=512, verbose=False)
    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
    out = inference(pairs, model, dev, batch_size=8, verbose=False)
    built = J7.build_downstream_sets(out, imgpaths, gt_depths, gt_poses, intr)
    if built is None:
        return None
    X, w, gt, vids, cams = built
    mask = np.ones(w.shape, dtype=bool)
    return X, w, mask, gt, vids, cams


def _tonp(x):
    return x.detach().float().cpu().numpy()


def build_vggt(model, dev, imgpaths, gt_depths, gt_poses, intr, grid_step=8, rel_depth_tol=0.10, min_cand=3):
    FX, FY, CX, CY = intr
    images = load_and_preprocess_images(imgpaths).to(dev)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            pred = model(images)
    wp = _tonp(pred["world_points"])
    wc = _tonp(pred["world_points_conf"])
    dep = _tonp(pred["depth"])
    if wp.ndim == 5:
        wp = wp[0]
    if wc.ndim == 4:
        wc = wc[0]
    if dep.ndim == 5:
        dep = dep[0]
    if dep.shape[-1] == 1:
        dep = dep[..., 0]
    ext, K = pose_encoding_to_extri_intri(pred["pose_enc"].float(), images.shape[-2:])
    ext = _tonp(ext)
    K = _tonp(K)
    if ext.ndim == 4:
        ext = ext[0]
    if K.ndim == 4:
        K = K[0]
    S, Hd, Wd, _ = wp.shape
    sx, sy = J3.W0 / float(Wd), J3.H0 / float(Hd)

    X_list, w_list, m_list, gt_list, vid_list, cam_list = [], [], [], [], [], []
    for a in range(S):
        dm = gt_depths[a]
        P_gt = gt_poses[a]
        R_gt, t_gt = P_gt[:3, :3], P_gt[:3, 3]
        yy, xx = np.meshgrid(np.arange(0, Hd, grid_step), np.arange(0, Wd, grid_step), indexing="ij")
        yy, xx = yy.ravel(), xx.ravel()
        uu = np.clip((xx * sx).astype(int), 0, J3.W0 - 1)
        vv = np.clip((yy * sy).astype(int), 0, J3.H0 - 1)
        zg = dm[vv, uu]
        valid = (zg > 0.05) & (zg < 8.0)
        if not np.any(valid):
            continue
        yy, xx, uu, vv, zg = yy[valid], xx[valid], uu[valid], vv[valid], zg[valid]
        gt_cam = np.stack([(uu - CX) / FX * zg, (vv - CY) / FY * zg, zg], axis=1)
        gt_w = gt_cam @ R_gt.T + t_gt[None, :]
        M = len(yy)
        cand_x = [wp[a, yy, xx]]
        cand_w = [wc[a, yy, xx]]
        cand_m = [np.ones(M, dtype=bool)]
        Pa = wp[a, yy, xx]  # [M, 3] reference prediction in VGGT world
        for b in range(S):
            if b == a:
                continue
            Rb, tb = ext[b, :3, :3], ext[b, :3, 3]
            Pc = Pa @ Rb.T + tb[None, :]
            z = Pc[:, 2]
            ok = z > 1e-6
            zs = np.where(ok, z, 1.0)
            px = K[b, 0, 0] * Pc[:, 0] / zs + K[b, 0, 2]
            py = K[b, 1, 1] * Pc[:, 1] / zs + K[b, 1, 2]
            ok &= (px >= 0) & (px <= Wd - 1) & (py >= 0) & (py <= Hd - 1)
            pxi = np.clip(np.round(px).astype(int), 0, Wd - 1)
            pyi = np.clip(np.round(py).astype(int), 0, Hd - 1)
            db = dep[b, pyi, pxi]
            ok &= np.abs(db - z) <= rel_depth_tol * np.maximum(z, 1e-6)
            cand_x.append(wp[b, pyi, pxi])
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
        vid_list.append(np.full(int(keep.sum()), a, dtype=int))
        cam_list.append(gt_cam[keep])
    if not X_list:
        return None
    X = np.concatenate(X_list, axis=0)
    w = np.concatenate(w_list, axis=0)
    mask = np.concatenate(m_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    vids = np.concatenate(vid_list, axis=0)
    cams = np.concatenate(cam_list, axis=0)
    if len(X) > 10000:
        pick = np.random.RandomState(42).choice(len(X), 10000, replace=False)
        X, w, mask, gt, vids, cams = X[pick], w[pick], mask[pick], gt[pick], vids[pick], cams[pick]
    return X, w, mask, gt, vids, cams


def evaluate(pred, gt, vids, cams, gt_poses):
    met, pt_e = J3.eval_reconstruction_and_pose(pred, gt, vids, cams, gt_poses)
    pe = pt_e[np.isfinite(pt_e)]
    met["p99"] = float(np.percentile(pe, 99)) if len(pe) else None
    met["max_err"] = float(np.max(pe)) if len(pe) else None
    return met


def better(a, b, k):
    if a is None or b is None:
        return None
    return (a > b) if k in HIGHER_BETTER else (a < b)


def summarize(bb_res, scenes):
    summ = {}
    for reg in REGIMES:
        have = [s for s in scenes if reg in bb_res.get(s, {})]
        if not have:
            continue
        summ[reg] = {}
        for m in METHODS:
            vals = [bb_res[s][reg][m] for s in have if m in bb_res[s][reg]]
            summ[reg][m] = {k: (float(np.mean([v[k] for v in vals if v.get(k) is not None]))
                                if any(v.get(k) is not None for v in vals) else None) for k in KEYS}
            summ[reg][m]["n_scenes"] = len(vals)
        wins = {}
        for ours in OURS:
            wins[ours] = {}
            for base in BASELINES:
                wins[ours][base] = {}
                for k in KEYS:
                    cnt, n = 0, 0
                    for s in have:
                        r = bb_res[s][reg]
                        if ours in r and base in r:
                            b_ = better(r[ours].get(k), r[base].get(k), k)
                            if b_ is not None:
                                n += 1
                                cnt += int(b_)
                    wins[ours][base][k] = {"scenes_better": cnt, "n_scenes": n}
        summ[reg]["_scene_wins_ours_vs_baselines_"] = wins
        # best method per key (scene-mean)
        best = {}
        for k in KEYS:
            cand = [(m, summ[reg][m][k]) for m in METHODS if summ[reg][m].get(k) is not None]
            if cand:
                bm = max(cand, key=lambda t: t[1]) if k in HIGHER_BETTER else min(cand, key=lambda t: t[1])
                best[k] = {"method": bm[0], "value": bm[1]}
        summ[reg]["_best_scene_mean_"] = best
    return summ


def job3_parity():
    """Compare job10 natural/adv_20/adv_unbounded pairwise results with job3 outputs (same protocol)."""
    import json
    p = f"{RESULTS_ROOT}/job3_downstream_recon/results_downstream_recon.json"
    if not os.path.exists(p):
        return {"available": False}
    with open(p) as f:
        j3 = json.load(f)
    out = {}
    for bb in ("mast3r", "dust3r"):
        out[bb] = {}
        for s, sres in ALL.get(bb, {}).items():
            if s.startswith("_") or s not in j3.get(bb, {}):
                continue
            for reg in ("natural", "adv_20", "adv_unbounded_1e6"):
                if reg not in sres or reg not in j3[bb][s]:
                    continue
                diffs = []
                for m in BASELINES:
                    if m in sres[reg] and m in j3[bb][s][reg]:
                        a, b = sres[reg][m].get("chamfer"), j3[bb][s][reg][m].get("chamfer")
                        if a is not None and b is not None:
                            diffs.append(abs(a - b))
                if diffs:
                    out[bb][f"{s}|{reg}"] = {"max_abs_chamfer_diff_shared_baselines": float(max(diffs)), "n": len(diffs)}
    return out


def make_figures():
    plt = set_large_fonts()
    bbs = [bb for bb in BACKBONES if bb in ALL and any(not s.startswith("_") for s in ALL[bb])]
    if not bbs:
        return
    colors = {}
    cmap = plt.get_cmap("tab20")
    for i, m in enumerate(METHODS):
        colors[m] = cmap(i % 20)
    for metric, stem, ylab in (("chamfer", "fig_job10_downstream_chamfer", "Scene-mean Chamfer distance (m)"),
                               ("fscore_5cm", "fig_job10_downstream_fscore", "Scene-mean F-score @ 5 cm")):
        fig, axes = plt.subplots(len(bbs), len(REGIMES), figsize=(9.0 * len(REGIMES), 7.0 * len(bbs)), squeeze=False)
        for r, bb in enumerate(bbs):
            summ = ALL[bb].get("_SCENE_MEAN_", {})
            for c, reg in enumerate(REGIMES):
                ax = axes[r][c]
                if reg not in summ:
                    ax.axis("off")
                    continue
                vals = [summ[reg][m].get(metric) for m in METHODS]
                xs = np.arange(len(METHODS))
                bars = ax.bar(xs, [np.nan if v is None else v for v in vals],
                              color=[colors[m] for m in METHODS],
                              edgecolor=["black" if m in OURS else "none" for m in METHODS],
                              linewidth=[2.5 if m in OURS else 0 for m in METHODS],
                              hatch=["//" if m in OURS else "" for m in METHODS])
                ax.set_xticks(xs)
                ax.set_xticklabels(METHODS, rotation=55, ha="right", fontsize=16)
                ax.tick_params(axis="y", labelsize=17)
                ax.set_title(f"{bb.upper()} | {reg}", fontsize=22)
                if c == 0:
                    ax.set_ylabel(ylab, fontsize=20)
                finite = [v for v in vals if v is not None]
                if finite:
                    lo, hi = min(finite), max(finite)
                    if metric == "chamfer":
                        ax.set_ylim(0, hi * 1.18)
                    else:
                        ax.set_ylim(max(0, lo - 0.15 * (hi - lo + 1e-6)), min(1.0, hi + 0.12 * (hi - lo + 1e-6)))
                    for x, v in zip(xs, vals):
                        if v is not None:
                            ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=13, rotation=90)
                    if metric == "chamfer":
                        ax.set_ylim(0, hi * 1.30)
                ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Downstream estimated-pose 3D reconstruction (hatched/outlined = aniso_mcd family)", fontsize=26)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        save_fig(fig, f"{OUT_DIR}/{stem}")


def main():
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job10] downstream aniso_mcd benchmark on {dev}", flush=True)
    for bb in BACKBONES:
        print(f"\n[Job10] Loading {bb} ...", flush=True)
        try:
            model = load_model(bb, dev)
        except Exception as ex:
            print(f"[ERROR load {bb}] {ex}", flush=True)
            traceback.print_exc()
            continue
        ALL[bb] = {}
        done = []
        for ds, sc in TASKS:
            key = f"{ds}_{sc}"
            t0 = time.time()
            try:
                imgpaths, gt_depths, gt_poses, intr = J3.load_scene_data(ds, sc, nfr=10)
                if bb == "vggt":
                    built = build_vggt(model, dev, imgpaths, gt_depths, gt_poses, intr)
                else:
                    built = build_pairwise(model, dev, imgpaths, gt_depths, gt_poses, intr)
                if built is None:
                    print(f"  [SKIP] {bb} {key}: no candidate sets", flush=True)
                    continue
                X, w, mask, gt, vids, cams = built
                sres = {"n_sets": int(len(X)), "n_cand": int(X.shape[1]),
                        "mean_valid_cand": float(mask.sum(axis=1).mean())}
                regimes = [("natural", X, w, mask, gt, vids, cams)]
                sub = min(len(X), 4000)
                for atk in ("adv_20", "adv_40", "adv_unbounded_1e6"):
                    Xc, wc = apply_contamination(X[:sub], w[:sub], mask[:sub], regime=atk, seed=11)
                    regimes.append((atk, Xc, wc, mask[:sub], gt[:sub], vids[:sub], cams[:sub]))
                for reg, Xr, wr, mr, gr, vr, cr in regimes:
                    preds = run_methods(Xr, wr, mr, METHODS, device=dev)
                    sres[reg] = {}
                    for m in METHODS:
                        met = evaluate(preds[m], gr, vr, cr, gt_poses)
                        sres[reg][m] = met
                        ROWS.append({"backbone": bb, "dataset": ds, "scene": sc, "regime": reg, "method": m,
                                     "n_sets": int(len(Xr)), **met})
                ALL[bb][key] = sres
                done.append(key)
                print(f"  [{bb:6s} {key:50s}] ({time.time()-t0:.1f}s) sets={len(X)} K={X.shape[1]} | " + " | ".join(
                    f"{reg}: chamfer cm={sres[reg]['coord_median']['chamfer']:.4f} huber={sres[reg]['huber']['chamfer']:.4f} "
                    f"tukey_wgm={sres[reg]['aniso_mcd_tukey_wgm']['chamfer']:.4f} ft_mean={sres[reg]['aniso_mcd_ft_mean']['chamfer']:.4f}"
                    for reg in REGIMES), flush=True)
            except Exception as ex:
                print(f"  [ERROR] {bb} {ds} {sc}: {ex}", flush=True)
                traceback.print_exc()
            flush()
        summ = summarize(ALL[bb], done)
        ALL[bb]["_SCENE_MEAN_"] = summ
        for reg, bym in summ.items():
            for m in METHODS:
                ROWS.append({"backbone": bb, "dataset": "ALL", "scene": "SCENE_MEAN", "regime": reg, "method": m, **bym[m]})
        flush()
        del model
        torch.cuda.empty_cache()
    try:
        ALL["_job3_parity_check"] = job3_parity()
    except Exception as ex:
        ALL["_job3_parity_check"] = {"error": str(ex)}
    try:
        make_figures()
    except Exception as ex:
        print(f"[ERROR figures] {ex}", flush=True)
        traceback.print_exc()
    ALL["_runtime_s"] = time.time() - t_start
    flush()
    print(f"\n[Job10] DONE in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
