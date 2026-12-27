import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from hltgeo.paths import BASE as HLTGEO_ROOT, DATA_ROOT, CKPT_ROOT, RESULTS_ROOT, add_external_paths  # noqa: E402
"""Job 13A2: Complete Held-out Validation (TUM Dynamic + 7-Scenes seq-02),
VGGT Multi-Window & Pure-Geometric Anisotropic MCD test, and Compiled Speed Benchmark.
"""
import os
import sys
import time
import traceback
import numpy as np
import torch
from PIL import Image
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
from hltgeo import round2_common as RC
from hltgeo import fast_aniso as FA
from hltgeo import fast_skip_aniso as FSA
from hltgeo.exp_common import batched_wgeomedian, batched_conf_mean, apply_contamination, save_json
from experiments.run_job13a_val_speed_vggt import ext_metrics, umeyama_sim3, build_vggt_sets_diag, J7_build, bench_gpu

OUT_DIR = f"{RESULTS_ROOT}/job13"
MAST3R_CKPT = f"{CKPT_ROOT}/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"


def tum_pose_to_mat(pq):
    tx, ty, tz, qx, qy, qz, qw = [float(x) for x in pq]
    n = np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw) + 1e-12
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    R = np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)
    P = np.eye(4, dtype=np.float64)
    P[:3, :3] = R
    P[:3, 3] = [tx, ty, tz]
    return P


def load_val_scene_fixed(kind, name, stride=40, nfr=10, seq="seq-02", start_idx=0, end_idx=None):
    if kind == "7scenes":
        seq_dir = f"{DATA_ROOT}/7scenes/{name}/{seq}"
        frames = [start_idx + i * stride for i in range(nfr)]
        imgpaths = [f"{seq_dir}/frame-{fi:06d}.color.png" for fi in frames]
        imgpaths = [p for p in imgpaths if os.path.exists(p)]
        frames = [int(os.path.basename(p).split("-")[1].split(".")[0]) for p in imgpaths]
        gt_depths, gt_poses = [], []
        for fi in frames:
            d, P = J1.load_gt_frame(seq_dir, fi)
            d = np.where((d == 65535) | (d <= 0), 0.0, d / 1000.0)
            gt_depths.append(d)
            gt_poses.append(P)
        return imgpaths, gt_depths, gt_poses, (585.0, 585.0, 320.0, 240.0)
    else:
        seq_dir = f"{DATA_ROOT}/tum/{name}"
        trip = J2.associate_triplets(seq_dir, step=1, nfr=10000)
        trip = trip[start_idx:end_idx]
        idx = np.linspace(0, len(trip) - 1, min(nfr, len(trip))).astype(int)
        sub = [trip[i] for i in idx]
        imgpaths = [f"{seq_dir}/{r}" for r, _, _ in sub]
        gt_depths, gt_poses = [], []
        for _, dp, pq in sub:
            d = np.array(Image.open(f"{seq_dir}/{dp}")).astype(np.float64) / 5000.0
            P = tum_pose_to_mat(pq)
            gt_depths.append(d)
            gt_poses.append(P)
        cam = "freiburg1" if "freiburg1" in name else ("freiburg2" if "freiburg2" in name else "freiburg3")
        return imgpaths, gt_depths, gt_poses, J2.INTR[cam]


def run_compiled_speed_bench(dev):
    print("\n=== COMPILED / LOW-ITER SPEED BENCH (512x384, N=10, GH200) ===", flush=True)
    M, N = 512 * 384, 10
    rng = torch.Generator(device=dev)
    rng.manual_seed(42)
    X = torch.randn((M, N, 3), device=dev, dtype=torch.float32, generator=rng) * 0.02
    w = torch.rand((M, N), device=dev, dtype=torch.float32, generator=rng) * 4.0 + 1.0
    n_out = int(M * 0.25)
    X[:n_out, 0, :] += 0.5
    X[:n_out, 1, :] += 0.4

    # Test low-iter fast_skip (it_m0=8, it_core=4, it_est=10) + torch.compile on _aniso_mcd_core
    compiled_core = torch.compile(FSA._aniso_mcd_core, mode="reduce-overhead")

    def fast_skip_compiled(X, w, fusion="mean", skip_tau=3.0, it_m0=8, it_core=4, it_est=10):
        B, N_, _ = X.shape
        m_coord = FSA._coord_median(X, None)
        r_c = torch.linalg.norm(X - m_coord[:, None, :], dim=2)
        s_c = RC._nanmed(r_c, torch.ones((B, N_), dtype=torch.bool, device=X.device)).clamp_min(1e-12)
        r_max = r_c.max(dim=1).values
        active = r_max > (skip_tau * s_c)
        wmed = RC._nanmed(w, torch.ones((B, N_), dtype=torch.bool, device=X.device))
        wbar = torch.minimum(w, 4.0 * wmed[:, None])
        sw = wbar.sum(dim=1, keepdim=True)
        est = (wbar[..., None] * X).sum(dim=1) / sw.clamp_min(1e-12)
        act_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
        if act_idx.numel() > 0:
            est_act = compiled_core(
                X[act_idx], w[act_idx], None, m_coord[act_idx],
                1.0, 3.5, 4.0, fusion, 0.15, True, 1.0, it_m0, it_core, it_est
            )
            est[act_idx] = est_act
        return est

    # Also test fully-fused compiled branchless (no nonzero sync!) with it=8/4/10
    compiled_full_mean = torch.compile(
        lambda X, w: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean",
                                             ridge=0.15, adaptive_ridge=True, it_m0=8, it_core=4, it_est=10, skip_tau=0.0),
        mode="reduce-overhead"
    )
    compiled_full_wgm = torch.compile(
        lambda X, w: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm",
                                             ridge=0.15, adaptive_ridge=True, it_m0=8, it_core=4, it_est=10, skip_tau=0.0),
        mode="reduce-overhead"
    )

    out = []
    cmed_ms = None
    for name, fn in [
        ("coord_median", lambda: FSA._coord_median(X, None)),
        ("job12_aniso_wgm", lambda: FA.strict_core_aniso_diag_fast(X, w, tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm")["est"]),
        ("fast_skip30_it8_mean", lambda: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", ridge=0.15, adaptive_ridge=True, it_m0=8, it_core=4, it_est=10, skip_tau=3.0)),
        ("fast_skip30_it8_wgm", lambda: FSA.fast_skip_aniso_mcd(X, w, tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, it_m0=8, it_core=4, it_est=10, skip_tau=3.0)),
        ("compiled_full_it8_mean", lambda: compiled_full_mean(X, w)),
        ("compiled_full_it8_wgm", lambda: compiled_full_wgm(X, w)),
        ("compiled_skip30_it8_mean", lambda: fast_skip_compiled(X, w, fusion="mean", skip_tau=3.0)),
    ]:
        try:
            med_ms, p90_ms, mem_mb = bench_gpu(fn, n_warm=5, n_rep=20)
            if name == "coord_median": cmed_ms = med_ms
            row = {"method": name, "median_ms": round(med_ms, 3), "p90_ms": round(p90_ms, 3),
                   "fps": round(1000.0/med_ms, 1), "vs_cmed": round(med_ms/cmed_ms, 2) if cmed_ms else None, "mem_mb": round(mem_mb, 1)}
            out.append(row)
            print(f"  {name:26s}: {med_ms:6.2f} ms ({1000/med_ms:6.1f} fps) | vs_cmed={row['vs_cmed']}x | mem={mem_mb:.0f}MB", flush=True)
        except Exception as ex:
            print(f"  [ERR {name}]: {ex}", flush=True)
    return out


def eval_extended(X, w, mask, gt, depths, dev):
    Xt = torch.tensor(X, device=dev, dtype=torch.float32)
    wt = torch.tensor(w, device=dev, dtype=torch.float32)
    mt = torch.tensor(mask, device=dev, dtype=torch.bool)
    out = {}
    with torch.no_grad():
        out["coord_median"] = ext_metrics(FSA._coord_median(Xt, mt).cpu().numpy(), gt, depths)
        out["wgm"] = ext_metrics(batched_wgeomedian(Xt, wt, mask=mt, it=60).cpu().numpy(), gt, depths)
        out["conf_mean"] = ext_metrics(batched_conf_mean(Xt, wt, mask=mt).cpu().numpy(), gt, depths)
        for name, kw in [
            ("orig_tukey_wgm", dict(tau1=0.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.1, adaptive_ridge=False, w_power=1.0, skip_tau=0.0)),
            ("ft_wgm_c4_ar", dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, w_power=1.0, skip_tau=0.0)),
            ("ft_mean_c4_ar", dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", ridge=0.15, adaptive_ridge=True, w_power=1.0, skip_tau=0.0)),
            ("fast_skip_mean_c4", dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="mean", ridge=0.15, adaptive_ridge=True, w_power=1.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0)),
            ("fast_skip_wgm_c4", dict(tau1=1.0, tau2=3.5, cap=4.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, w_power=1.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0)),
            ("geom_aniso_mean", dict(tau1=1.0, tau2=3.5, cap=2.0, fusion="mean", ridge=0.15, adaptive_ridge=True, w_power=0.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0)),
            ("geom_aniso_wgm", dict(tau1=1.0, tau2=3.5, cap=2.0, fusion="wgm", ridge=0.15, adaptive_ridge=True, w_power=0.0, it_m0=8, it_core=4, it_est=10, skip_tau=3.0)),
            ("geom_tukey_mean", dict(tau1=0.0, tau2=3.5, cap=2.0, fusion="mean", ridge=0.15, adaptive_ridge=True, w_power=0.0, it_m0=8, it_core=4, it_est=10, skip_tau=0.0)),
        ]:
            est = FSA.fast_skip_aniso_mcd(Xt, wt, mt, **kw).cpu().numpy()
            out[name] = ext_metrics(est, gt, depths)
    return out


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ALL = {}
    ALL["compiled_speed"] = run_compiled_speed_bench(dev)

    tum_val = [
        ("tum", "rgbd_dataset_freiburg3_walking_static", dict(nfr=10, start_idx=0, end_idx=300)),
        ("tum", "rgbd_dataset_freiburg2_xyz", dict(nfr=10, start_idx=0, end_idx=600)),
    ]
    all_val = [
        ("7scenes", "chess", dict(stride=40, nfr=10, seq="seq-02")),
        ("7scenes", "stairs", dict(stride=40, nfr=10, seq="seq-02")),
    ] + tum_val

    print("\n=== TUM VAL (MASt3R & DUSt3R) + GEOM ANISO CHECK ===", flush=True)
    ALL["val_geom"] = {}
    for bb in ("mast3r", "dust3r"):
        model = AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(dev).eval() if bb == "mast3r" else AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(dev).eval()
        ALL["val_geom"][bb] = {}
        for kind, name, kw in all_val:
            imgpaths, gt_depths, gt_poses, intr = load_val_scene_fixed(kind, name, **kw)
            images = load_images(imgpaths, size=512, verbose=False)
            pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
            out_inf = inference(pairs, model, dev, batch_size=8, verbose=False)
            built = J7_build(out_inf, imgpaths, gt_depths, gt_poses, intr)
            if built is None: continue
            X, w, gt, depths = built
            mask = np.ones(w.shape, dtype=bool)
            res = eval_extended(X, w, mask, gt, depths, dev)
            ALL["val_geom"][bb][name] = res
            print(f"  [{bb:6s} {name[:24]:24s}] cmed={res['coord_median']['median']*100:5.2f} (p90={res['coord_median']['p90']*100:5.1f}) | "
                  f"orig={res['orig_tukey_wgm']['median']*100:5.2f} | skip_m={res['fast_skip_mean_c4']['median']*100:5.2f} (p90={res['fast_skip_mean_c4']['p90']*100:5.1f}) | "
                  f"geom_m={res['geom_aniso_mean']['median']*100:5.2f} (p90={res['geom_aniso_mean']['p90']*100:5.1f}) | "
                  f"geom_t={res['geom_tukey_mean']['median']*100:5.2f} (p90={res['geom_tukey_mean']['p90']*100:5.1f})", flush=True)
        del model
        torch.cuda.empty_cache()

    print("\n=== VGGT VAL (ALL 4 SCENES, wp_notol & dep_notol, WITH GEOM ANISO) ===", flush=True)
    vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
    ALL["vggt_val_geom"] = {}
    for kind, name, kw in all_val:
        imgpaths, gt_depths, gt_poses, intr = load_val_scene_fixed(kind, name, **kw)
        ALL["vggt_val_geom"][name] = {}
        for tag, head, tol in [("wp_notol", "world_points", None), ("dep_notol", "depth", None)]:
            built = build_vggt_sets_diag(vggt, dev, imgpaths, gt_depths, gt_poses, intr, head=head, rel_depth_tol=tol)
            if built is None: continue
            X, w, mask, gt, depths = built
            res = eval_extended(X, w, mask, gt, depths, dev)
            ALL["vggt_val_geom"][name][tag] = res
            print(f"  [VGGT {name[:20]:20s} {tag:9s}] cmed={res['coord_median']['median']*100:5.2f} (p90={res['coord_median']['p90']*100:5.1f}) | "
                  f"wgm={res['wgm']['median']*100:5.2f} (p90={res['wgm']['p90']*100:5.1f}) | "
                  f"orig={res['orig_tukey_wgm']['median']*100:5.2f} (p90={res['orig_tukey_wgm']['p90']*100:5.1f}) | "
                  f"geom_m={res['geom_aniso_mean']['median']*100:5.2f} (p90={res['geom_aniso_mean']['p90']*100:5.1f}) | "
                  f"geom_t={res['geom_tukey_mean']['median']*100:5.2f} (p90={res['geom_tukey_mean']['p90']*100:5.1f})", flush=True)
    del vggt
    torch.cuda.empty_cache()
    save_json(f"{OUT_DIR}/summary_job13a2.json", ALL)
    print("=== DONE JOB 13A2 ===", flush=True)


if __name__ == "__main__":
    main()
