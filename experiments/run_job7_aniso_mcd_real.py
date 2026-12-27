import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 7: aniso_mcd_tukey / aniso_mcd_ft (strict 50%-core anisotropic estimators from job6b) on REAL cached/backbone clusters.
1. 7-Scenes wide-baseline stride 10 & 20, MASt3R + DUSt3R: clean, realistic_lowconf, adv_40, adv_unbounded_1e6.
2. TUM hard regimes (static, dynamic, low-texture), MASt3R + DUSt3R + VGGT: natural, adv_40, adv_unbounded_1e6.
3. Downstream estimated-pose 3D reconstruction (job3 setup), 7-Scenes + TUM, MASt3R + DUSt3R:
   natural, adv_20, adv_unbounded_1e6, with per-scene Chamfer, accuracy, completeness, P90, P99, max, F5, ATE.
All methods are evaluated on exactly the same candidate sets (paired comparison).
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

from experiments import run_job1_7scenes_wb as J1
from experiments import run_job2_tum_hard as J2
from experiments import run_job3_downstream_recon as J3
from hltgeo.round2_common import JOB7_METHODS, NEW_METHODS, run_methods, save_json, save_summary_csv
from hltgeo.exp_common import compute_metrics, apply_contamination, paired_significance

OUT_DIR = f"{RESULTS_ROOT}/job7"
os.makedirs(OUT_DIR, exist_ok=True)
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

ALL = {}
ROWS = []


def flush():
    save_json(f"{OUT_DIR}/summary_job7.json", ALL)
    save_summary_csv(f"{OUT_DIR}/results_job7.csv", ROWS)


def load_pair_model(bb, dev):
    if bb == "mast3r":
        return AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval()
    return AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()


def pooled_summary(errs_by_m, methods):
    pooled = {m: np.concatenate(errs_by_m[m]) for m in methods if errs_by_m[m]}
    met = {m: compute_metrics(pooled[m]) for m in pooled}
    sig = {}
    for ours in NEW_METHODS:
        if ours in pooled:
            sig[ours] = {b: paired_significance(pooled[ours], pooled[b])
                         for b in ("coord_median", "conf_mean", "huber", "gwgm_orig", "tc_gwgm", "core_ft_mean") if b in pooled}
    return met, sig


# ------------------------------------------------------------------ Part 1: 7-Scenes
def part1(dev):
    ALL["part1_7scenes_wb"] = {}
    for bb in ("mast3r", "dust3r"):
        model = load_pair_model(bb, dev)
        ALL["part1_7scenes_wb"][bb] = {}
        for stride in (10, 20):
            pools = {}
            ALL["part1_7scenes_wb"][bb][f"stride_{stride}"] = {}
            for scene in J1.SCENES:
                t0 = time.time()
                try:
                    seq_dir = f"{DATA_ROOT}/7scenes/{scene}/seq-01"
                    frames = [i * stride for i in range(J1.NFR)]
                    imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames]
                    imgpaths = [p for p in imgpaths if os.path.exists(p)]
                    frames = [int(os.path.basename(p).split("-")[1].split(".")[0]) for p in imgpaths]
                    if len(imgpaths) < 6:
                        continue
                    images = load_images(imgpaths, size=512, verbose=False)
                    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                    out = inference(pairs, model, dev, batch_size=8, verbose=False)
                    X, w, gt, scale = J1.build_candidate_sets_7scenes(out, frames, seq_dir, grid_step=J1.GRID_STEP)
                    if X is None:
                        continue
                    mask = np.ones(w.shape, dtype=bool)
                    sres = {"n_sets": int(len(X)), "n_views": int(X.shape[1])}
                    regimes = [("clean", X, w, gt, mask)]
                    for reg in ("realistic_lowconf", "adv_40", "adv_unbounded_1e6"):
                        Xc, wc = apply_contamination(X[:4000], w[:4000], mask[:4000], regime=reg, seed=stride + len(scene))
                        regimes.append((reg, Xc, wc, gt[:4000], mask[:4000]))
                    for reg, Xr, wr, gr, mr in regimes:
                        preds = run_methods(Xr, wr, mr, JOB7_METHODS, device=dev)
                        sres[reg] = {}
                        for m in JOB7_METHODS:
                            e = np.linalg.norm(preds[m] - gr, axis=1)
                            met = compute_metrics(e)
                            sres[reg][m] = met
                            pools.setdefault(reg, {mm: [] for mm in JOB7_METHODS})[m].append(e)
                            ROWS.append({"part": "7scenes_wb", "backbone": bb, "stride": stride, "scene": scene,
                                         "regime": reg, "method": m, **met})
                    ALL["part1_7scenes_wb"][bb][f"stride_{stride}"][scene] = sres
                    print(f"  [P1 {bb} s={stride} {scene}] ({time.time()-t0:.1f}s) clean med: cm={sres['clean']['coord_median']['median']:.4f} "
                          f"tukey_wgm={sres['clean']['aniso_mcd_tukey_wgm']['median']:.4f} ft_mean={sres['clean']['aniso_mcd_ft_mean']['median']:.4f} | "
                          f"adv1e6 med: cm={sres['adv_unbounded_1e6']['coord_median']['median']:.4f} tukey_wgm={sres['adv_unbounded_1e6']['aniso_mcd_tukey_wgm']['median']:.4f}", flush=True)
                except Exception as ex:
                    print(f"  [ERROR P1] {bb} {scene} s={stride}: {ex}", flush=True)
                    traceback.print_exc()
            for reg, eb in pools.items():
                met, sig = pooled_summary(eb, JOB7_METHODS)
                ALL["part1_7scenes_wb"][bb][f"stride_{stride}"][f"_POOLED_{reg}_"] = {"metrics": met, "significance": sig}
                for m, v in met.items():
                    ROWS.append({"part": "7scenes_wb", "backbone": bb, "stride": stride, "scene": "POOLED", "regime": reg, "method": m, **v})
            flush()
        del model
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ Part 2: TUM
def part2(dev):
    ALL["part2_tum_hard"] = {}
    for bb in ("mast3r", "dust3r", "vggt"):
        if bb == "vggt":
            model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
        else:
            model = load_pair_model(bb, dev)
        ALL["part2_tum_hard"][bb] = {}
        pools = {}
        for seq_name, cam, reg_type, step in J2.SEQUENCES:
            t0 = time.time()
            try:
                imgpaths, gtinfo, intr = J2.load_tum_frames(seq_name, cam, step, nfr=J2.NFR)
                if len(imgpaths) < 6:
                    continue
                if bb in ("mast3r", "dust3r"):
                    images = load_images(imgpaths, size=512, verbose=False)
                    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                    out = inference(pairs, model, dev, batch_size=8, verbose=False)
                    X, w, mask, gt, scale = J2.build_sets_pairwise(out, gtinfo, intr)
                else:
                    images = load_and_preprocess_images(imgpaths).to(dev)
                    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=dtype):
                            pred = model(images)
                    X, w, mask, gt, scale = J2.build_sets_vggt(pred, gtinfo, intr)
                if X is None or len(X) < 10:
                    continue
                sres = {"regime_type": reg_type, "n_sets": int(len(X)), "n_cand": int(X.shape[1])}
                regimes = [("natural", X, w, gt, mask)]
                sub = min(len(X), 3000)
                for atk in ("adv_40", "adv_unbounded_1e6"):
                    Xc, wc = apply_contamination(X[:sub], w[:sub], mask[:sub], regime=atk, seed=7)
                    regimes.append((atk, Xc, wc, gt[:sub], mask[:sub]))
                for reg, Xr, wr, gr, mr in regimes:
                    preds = run_methods(Xr, wr, mr, JOB7_METHODS, device=dev)
                    sres[reg] = {}
                    for m in JOB7_METHODS:
                        e = np.linalg.norm(preds[m] - gr, axis=1)
                        met = compute_metrics(e)
                        sres[reg][m] = met
                        pools.setdefault((reg_type, reg), {mm: [] for mm in JOB7_METHODS})[m].append(e)
                        ROWS.append({"part": "tum_hard", "backbone": bb, "regime_type": reg_type, "scene": seq_name,
                                     "regime": reg, "method": m, **met})
                ALL["part2_tum_hard"][bb][seq_name] = sres
                print(f"  [P2 {bb} {seq_name}] ({time.time()-t0:.1f}s) nat med: cm={sres['natural']['coord_median']['median']:.4f} "
                      f"tukey_wgm={sres['natural']['aniso_mcd_tukey_wgm']['median']:.4f} ft_mean={sres['natural']['aniso_mcd_ft_mean']['median']:.4f}", flush=True)
            except Exception as ex:
                print(f"  [ERROR P2] {bb} {seq_name}: {ex}", flush=True)
                traceback.print_exc()
        ALL["part2_tum_hard"][bb]["_POOLED_"] = {}
        for (rt, reg), eb in pools.items():
            met, sig = pooled_summary(eb, JOB7_METHODS)
            ALL["part2_tum_hard"][bb]["_POOLED_"][f"{rt}|{reg}"] = {"metrics": met, "significance": sig}
            for m, v in met.items():
                ROWS.append({"part": "tum_hard", "backbone": bb, "regime_type": rt, "scene": "POOLED", "regime": reg, "method": m, **v})
        flush()
        del model
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ Part 3: downstream
def build_downstream_sets(out, imgpaths, gt_depths, gt_poses, intr):
    """Exact copy of job3's estimated-pose candidate construction."""
    FX, FY, CX, CY = intr
    est_poses, pair_map = J3.estimate_global_poses_from_pairs(out, len(imgpaths))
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
        preds_a, confs_a = [], []
        for b in range(n_views):
            if b == a:
                continue
            if (a, b) in pair_map:
                idx_ab = pair_map[(a, b)]
                pt = get(p1, "pts3d", idx_ab)
                cf = get(p1, "conf", idx_ab)
                preds_a.append(s_a * np.einsum("hwj,ij->hwi", pt, R_a) + t_a[None, None, :])
                confs_a.append(cf)
            if (b, a) in pair_map:
                idx_ba = pair_map[(b, a)]
                s_b, R_b, t_b = est_poses[b]
                pt2 = get(p2, "pts3d_in_other_view", idx_ba)
                cf2 = get(p2, "conf", idx_ba)
                preds_a.append(s_b * np.einsum("hwj,ij->hwi", pt2, R_b) + t_b[None, None, :])
                confs_a.append(cf2)
        if len(preds_a) < 6:
            continue
        pts_stack = np.stack(preds_a, axis=0)
        conf_stack = np.stack(confs_a, axis=0)
        K, Hs, Ws, _ = pts_stack.shape
        sx, sy = J3.W0 / float(Ws), J3.H0 / float(Hs)
        yy, xx = np.meshgrid(np.arange(0, Hs, 8), np.arange(0, Ws, 8), indexing="ij")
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
        X_list.append(pts_stack[:, yy, xx, :].transpose(1, 0, 2))
        w_list.append(conf_stack[:, yy, xx].T)
        gt_list.append(gt_w)
        vid_list.append(np.full(len(gt_w), a, dtype=int))
        cam_list.append(gt_cam)
    if not X_list:
        return None
    X = np.concatenate(X_list, axis=0)
    w = np.concatenate(w_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    vids = np.concatenate(vid_list, axis=0)
    cams = np.concatenate(cam_list, axis=0)
    if len(X) > 10000:
        pick = np.random.RandomState(42).choice(len(X), 10000, replace=False)
        X, w, gt, vids, cams = X[pick], w[pick], gt[pick], vids[pick], cams[pick]
    return X, w, gt, vids, cams


def part3(dev):
    ALL["part3_downstream_estpose"] = {}
    for bb in ("mast3r", "dust3r"):
        model = load_pair_model(bb, dev)
        ALL["part3_downstream_estpose"][bb] = {}
        acc = {}
        for ds, sc in J3.TASKS:
            t0 = time.time()
            try:
                imgpaths, gt_depths, gt_poses, intr = J3.load_scene_data(ds, sc, nfr=10)
                images = load_images(imgpaths, size=512, verbose=False)
                pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
                out = inference(pairs, model, dev, batch_size=8, verbose=False)
                built = build_downstream_sets(out, imgpaths, gt_depths, gt_poses, intr)
                if built is None:
                    continue
                X, w, gt, vids, cams = built
                mask = np.ones(w.shape, dtype=bool)
                sres = {"n_sets": int(len(X)), "n_cand": int(X.shape[1])}
                regimes = [("natural", X, w, gt, vids, cams)]
                sub = min(len(X), 4000)
                for atk in ("adv_20", "adv_unbounded_1e6"):
                    Xc, wc = apply_contamination(X[:sub], w[:sub], mask[:sub], regime=atk, seed=11)
                    regimes.append((atk, Xc, wc, gt[:sub], vids[:sub], cams[:sub]))
                for reg, Xr, wr, gr, vr, cr in regimes:
                    preds = run_methods(Xr, wr, mask[:len(Xr)], JOB7_METHODS, device=dev)
                    sres[reg] = {}
                    for m in JOB7_METHODS:
                        met, pt_e = J3.eval_reconstruction_and_pose(preds[m], gr, vr, cr, gt_poses)
                        pe = pt_e[np.isfinite(pt_e)]
                        met["p99"] = float(np.percentile(pe, 99))
                        met["max_err"] = float(np.max(pe))
                        sres[reg][m] = met
                        acc.setdefault(reg, {}).setdefault(m, []).append(met)
                        ROWS.append({"part": "downstream_estpose", "backbone": bb, "dataset": ds, "scene": sc,
                                     "regime": reg, "method": m, **met})
                ALL["part3_downstream_estpose"][bb][f"{ds}_{sc}"] = sres
                print(f"  [P3 {bb} {ds} {sc}] ({time.time()-t0:.1f}s) " + " | ".join(
                    f"{reg}: chamfer huber={sres[reg]['huber']['chamfer']:.4f} tc={sres[reg]['tc_gwgm']['chamfer']:.4f} "
                    f"ft_mean={sres[reg]['aniso_mcd_ft_mean']['median'] and sres[reg]['aniso_mcd_ft_mean']['chamfer']:.4f}"
                    for reg in sres if reg not in ("n_sets", "n_cand")), flush=True)
            except Exception as ex:
                print(f"  [ERROR P3] {bb} {ds} {sc}: {ex}", flush=True)
                traceback.print_exc()
            flush()
        # scene-averaged summary + huber diagnosis
        summ = {}
        keys = ["chamfer", "acc_mean", "comp_mean", "median", "p90", "p99", "max_err", "fscore_5cm", "fscore_10cm", "ate_rmse"]
        for reg, bym in acc.items():
            summ[reg] = {}
            for m, lst in bym.items():
                summ[reg][m] = {k: float(np.mean([x[k] for x in lst if x.get(k) is not None])) for k in keys}
                ROWS.append({"part": "downstream_estpose", "backbone": bb, "dataset": "ALL", "scene": "SCENE_MEAN",
                             "regime": reg, "method": m, **summ[reg][m]})
            diag = {}
            for ours in list(NEW_METHODS) + ["tc_gwgm", "core_ft_mean", "coord_median", "unweighted_gm"]:
                if ours not in bym:
                    continue
                diag[ours] = {}
                for k in keys:
                    wins = 0
                    n = 0
                    for a_, h_ in zip(bym[ours], bym["huber"]):
                        if a_.get(k) is None or h_.get(k) is None:
                            continue
                        n += 1
                        wins += int(a_[k] > h_[k]) if k.startswith("fscore") else int(a_[k] < h_[k])
                    diag[ours][k] = {"scenes_better_than_huber": wins, "n_scenes": n}
            summ[reg]["_vs_huber_scene_wins_"] = diag
        ALL["part3_downstream_estpose"][bb]["_SCENE_MEAN_"] = summ
        flush()
        del model
        torch.cuda.empty_cache()


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Job7] aniso_mcd real-cluster evaluation on {dev}", flush=True)
    # sanity: batched strict-core estimator vs numpy job6b implementation
    try:
        from experiments.run_job6b_theory_fix import ANISO_MCD_TUKEY_WGM, ANISO_MCD_TUKEY_MEAN
        rng = np.random.RandomState(0)
        Xs = rng.randn(200, 11, 3)
        Xs[:50, :3] += 5.0
        ws = rng.uniform(1, 3, (200, 11))
        ws[:50, :3] *= 1e6
        pb = run_methods(Xs, ws, None, list(NEW_METHODS), device=dev)
        d1 = np.max([np.linalg.norm(pb["aniso_mcd_tukey_wgm"][i] - ANISO_MCD_TUKEY_WGM(Xs[i], ws[i])) for i in range(200)])
        d2 = np.max([np.linalg.norm(pb["aniso_mcd_tukey_mean"][i] - ANISO_MCD_TUKEY_MEAN(Xs[i], ws[i])) for i in range(200)])
        ALL["sanity_batched_vs_job6b_numpy_maxdiff"] = {"tukey_wgm": float(d1), "tukey_mean": float(d2)}
        print(f"[Job7] sanity batched-vs-numpy max diff: wgm={d1:.2e} mean={d2:.2e}", flush=True)
    except Exception as ex:
        print(f"[Job7] sanity check failed: {ex}", flush=True)
    for name, fn in (("part1", part1), ("part2", part2), ("part3", part3)):
        try:
            fn(dev)
        except Exception as ex:
            print(f"[ERROR] {name}: {ex}", flush=True)
            traceback.print_exc()
        flush()
    ALL["_runtime_s"] = time.time() - t0
    flush()
    print(f"\n[Job7] DONE in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
