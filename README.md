# Gated Robust Aggregation of Neural Pointmaps

Code, experiment scripts, and measured results for **gated robust aggregation**
of multi-view 3D pointmaps predicted by feed-forward neural reconstruction
models (MASt3R, DUSt3R, VGGT).

## Method overview

Feed-forward reconstruction models predict a dense pointmap for each input
view. When several views observe the same surface point, their predictions form
a small set of candidate 3D points with network confidences. Some views
hallucinate geometry (textureless regions, wide baselines, dynamic objects,
specular or deformable tissue), so a plain confidence-weighted average is pulled
away from the surface.

This repository implements robust aggregators that fuse those candidates:

- **Original estimators.** GWGM (gated weighted geometric median) and CGM
  (core-gated median): an unweighted geometric-median anchor, a MAD-based
  agreement gate on the confidences, and a weighted geometric median.
- **Revision estimators.**
  - **TC-GWGM**: a trimmed/core variant of GWGM.
  - **Core-FT**: a core-based estimate with a fixed-point (FT) update.
  - **Aniso-MCD**: a robust anisotropic (MCD-style) location and scatter
    estimate of the inlier core, combined with a Tukey or fixed-point
    redescending weight and either weighted-geometric-median fusion
    (suffix wgm) or weighted-mean fusion (suffix mean). The main configuration
    reported below is **Aniso-MCD-Tukey-WGM** (aniso_mcd_tukey_wgm).
- **Fast variants.** fast_aniso (closed-form 3x3 eigen-decomposition),
  fast_skip_aniso (skips the expensive refinement when the views already
  agree), and torch.compile versions used for the speed benchmark
  (compiled_full_wgm, compiled_skip30). The compiled configuration uses reduced
  iteration counts and is not numerically identical to aniso_mcd_tukey_wgm.

Baselines: confidence-weighted mean, weighted geometric median, unweighted
geometric median, coordinate-wise median, Huber, RANSAC, and the original
GWGM/CGM.

## Repository layout

```
hltgeo/                  estimator library
  __init__.py            public API: aggregate(), compiled_full_wgm(), METHODS
  upgraded_estimators.py, round2_common.py, exp_common.py
  fast_eigh.py, fast_aniso.py, fast_skip_aniso.py
  paths.py               DATA_ROOT / CKPT_ROOT / RESULTS_ROOT / EXT_ROOT configuration
experiments/             one script per revision experiment (jobs 1-15)
  analysis/              table, report, and figure scripts (large fonts)
examples/minimal_example.py
tests/test_estimators.py
slurm/                   generic Slurm templates (fill in <ACCOUNT>, <PROJECT_ROOT>)
results/job1 ... results/job15, results/upgraded_design
                         summaries (JSON/CSV), logs, and figures of the revision experiments
results/ (top level)     results of the original submission experiments
```

## Installation

```bash
git clone https://github.com/sarwanpasha/hlt_geo.git
cd hlt_geo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The estimator library and the minimal example run on CPU. The real-data
experiments need a CUDA GPU and the backbone code bases, cloned under ext/:

```bash
mkdir -p ext checkpoints
git clone --recursive https://github.com/naver/mast3r.git ext/mast3r   # includes dust3r and croco
git clone https://github.com/facebookresearch/vggt.git ext/vggt
pip install -r ext/mast3r/requirements.txt -r ext/mast3r/dust3r/requirements.txt
# MASt3R metric checkpoint, saved as
#   checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
# (download links are in the MASt3R README).
# DUSt3R (naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt) and VGGT (facebook/VGGT-1B)
# are loaded from the Hugging Face Hub on first use.
```

Paths are set with environment variables and default to folders inside the
repository:

| Variable | Default | Contents |
|---|---|---|
| HLTGEO_ROOT | repository root | base folder |
| DATA_ROOT | $HLTGEO_ROOT/data | datasets |
| CKPT_ROOT | $HLTGEO_ROOT/checkpoints | MASt3R checkpoint |
| RESULTS_ROOT | $HLTGEO_ROOT/results | experiment outputs |
| EXT_ROOT | $HLTGEO_ROOT/ext | ext/mast3r (with dust3r/ and dust3r/croco/) and ext/vggt |

## Data

Download the public datasets and arrange them as follows under DATA_ROOT:

```
data/
  7scenes/<scene>/seq-01/frame-XXXXXX.color.png, .depth.png, .pose.txt
      scene in chess, fire, heads, office, pumpkin, redkitchen, stairs
      (Microsoft 7-Scenes)
  tum/<sequence>/rgb.txt, depth.txt, groundtruth.txt, rgb/, depth/
      rgbd_dataset_freiburg1_xyz, rgbd_dataset_freiburg2_xyz,
      rgbd_dataset_freiburg3_long_office_household, rgbd_dataset_freiburg3_walking_xyz,
      rgbd_dataset_freiburg3_walking_halfsphere,
      rgbd_dataset_freiburg3_nostructure_notexture_far,
      rgbd_dataset_freiburg3_structure_notexture_far   (TUM RGB-D)
  endonerf/<clip>/images/*.png, depth/*.png, gt_masks/*.png
      clip in cutting_tissues_twice, pulling_soft_tissues   (EndoNeRF)
  bio_job15/c3vdv2/<sequence>/        (C3VDv2 colonoscopy: RGB, GT depth, poses)
  bio_job15/straw3d/extracted/straw3D_fresh/tables/manifest.csv   (Straw3D-Freshness)
```

Each dataset keeps its own license and terms of use.

## Minimal example

```bash
python examples/minimal_example.py
```

It synthesizes 4,000 pixels observed by 10 views, with about 30% hallucinated
views (some of them with high confidence), fuses them on the CPU in a few
seconds, and prints the error of each aggregator. Output from this repository:

```
Synthetic pointmaps: 4000 pixels x 10 views, ~30% hallucinated views
method                    mean err  median err   p90 err
conf_mean                   0.2110      0.2009    0.3577
coord_median                0.0217      0.0153    0.0340
aniso_mcd_tukey_wgm         0.0159      0.0128    0.0267
Elapsed: 2.9 s (CPU)
```

Using the aggregator on real backbone outputs:

```python
import numpy as np
import hltgeo

# pointmaps[i]: [H, W, 3] pointmap of view i, expressed in one common frame
# confs[i]:     [H, W]    confidence map of view i
# (For pairwise models such as MASt3R/DUSt3R, collect the per-pair predictions
#  for the same reference pixels; for VGGT use its world_points output.)
N = len(pointmaps)
H, W = pointmaps[0].shape[:2]
X = np.stack(pointmaps).transpose(1, 2, 0, 3).reshape(H * W, N, 3)   # [M, N, 3]
w = np.stack(confs).transpose(1, 2, 0).reshape(H * W, N)             # [M, N]

fused = hltgeo.aggregate(X, w, method="aniso_mcd_tukey_wgm")          # [M, 3]
fused = fused.reshape(H, W, 3)

# Other choices are listed in hltgeo.METHODS, e.g. "coord_median", "tc_gwgm",
# "aniso_mcd_ft_wgm".
# Fast compiled estimator used in the speed benchmark (falls back to eager
# execution if torch.compile is unavailable):
import torch
f = hltgeo.compiled_full_wgm()
fused_fast = f(torch.as_tensor(X).cuda(), torch.as_tensor(w).cuda())
```

## Tests

```bash
python -m pytest -q tests
```

21 tests check output shapes, finiteness, recovery of clean inliers,
robustness to minority outliers, and input validation (CPU, a few seconds).

## Reproducing the experiments

Run from the repository root. GPU jobs can also be submitted with the templates
in slurm/ after replacing <ACCOUNT> and <PROJECT_ROOT>. Scripts write under
RESULTS_ROOT; the committed copies are stored as results/jobN/. Jobs 1-5 write
to results/job1_7scenes_wb, results/job2_tum_hard,
results/job3_downstream_recon, results/job4_endonerf_bio and
results/interpretability; jobs 6 and 6b write to results/job6_theory_cpu and
results/job6b_theory_fix. Later jobs reuse cached candidate sets written by
jobs 1-3 (raw .npz caches are not committed).

| Job | Command | Experiment |
|---|---|---|
| 1 | python experiments/run_job1_7scenes_wb.py | 7-Scenes wide-baseline stride sweep, confidence calibration, contamination regimes |
| 2 | python experiments/run_job2_tum_hard.py | TUM RGB-D hard regimes (dynamic, low texture), MASt3R / DUSt3R / VGGT |
| 3 | python experiments/run_job3_downstream_recon.py | Downstream estimated-pose 3D reconstruction |
| 4 | python experiments/run_job4_endonerf_bio.py | EndoNeRF surgical scenes |
| 5 | python experiments/run_job5_interpretability.py | Gate / weight interpretability |
| 6 | python experiments/run_job6_theory_cpu.py | Synthetic theory checks (breakdown, anisotropy, runtime; CPU) |
| 6b | python experiments/run_job6b_theory_fix.py | Corrected breakdown / diagnosis figures (CPU) |
| 7 | python experiments/run_job7_aniso_mcd_real.py | Aniso-MCD estimators on real candidate sets |
| 8 | python experiments/run_job8_bio_endonerf_deep.py | Deeper EndoNeRF analysis |
| 9 | python experiments/run_job9_interp_v2.py | Interpretability v2: hallucination AUC, risk-coverage, ray alignment |
| 10 | python experiments/run_job10_downstream_aniso_mcd.py | Downstream reconstruction with Aniso-MCD |
| 11 | python experiments/run_job11_runtime_bench.py | Runtime benchmark |
| 11b | python experiments/run_job11b_aniso_fullimage.py | Full-image anisotropic runtime |
| 12 | python experiments/run_job12_runtime_bench.py, then python experiments/check_job12_correctness.py | Fast anisotropic runtime and numerical correctness |
| 13A | python experiments/run_job13a_val_speed_vggt.py and python experiments/run_job13a2.py | Held-out validation split and speed |
| 13B | python experiments/run_job13b_nat_hard_full.py | Held-out hard natural test scenes, downstream reconstruction, compiled speed |
| 14 | python experiments/run_job14_interp_v3.py | Interpretability v3: hallucination detection, sparsification, spatial attribution |
| 15A | python experiments/run_job15a_c3vdv2.py | C3VDv2 colonoscopy reconstruction |
| 15B | python experiments/run_job15b_straw3d.py | Straw3D-Freshness phenotyping |

Analysis and figures (from the repository root unless noted):

```bash
python experiments/analysis/verify_theory_and_design.py
python experiments/analysis/diagnose_tables.py
python experiments/analysis/replot_large_fonts.py
python experiments/analysis/analyze_job13b.py
for p in 1 2 3 4; do python experiments/analysis/report_part$p.py; done
python experiments/analysis/make_job13_figures.py
(cd results/job10 && python ../../experiments/analysis/plot_job10_large.py)
(cd results/job11 && python ../../experiments/analysis/plot_job11_large.py)
(cd results/job12 && python ../../experiments/analysis/plot_job12_large.py)
python experiments/analysis/plot_job14_large.py
python experiments/analysis/analyze_job15a.py
python experiments/analysis/analyze_job15b.py
python experiments/analysis/plot_job15.py
```

## Key results

Numbers are taken from the committed summaries. Errors are in cm unless noted;
lower is better.

| Experiment | Comparison | Result |
|---|---|---|
| Adversarial contamination (job 7, 40% outliers), median point error | Aniso-MCD-Tukey-WGM vs coordinate median | 7-Scenes stride 20: MASt3R 13.23 vs 14.80, DUSt3R 18.47 vs 20.25. TUM hard: MASt3R 18.95 vs 21.70, DUSt3R 24.09 vs 28.11, VGGT 3.14 vs 4.37. Consistent wins under adversarial contamination. |
| Adversarial contamination (job 13, 40% outliers), median error | Aniso-MCD-Tukey-WGM vs coordinate median | 24.40 / 21.06 / 8.94 / 7.94 vs 28.45 / 29.41 / 13.62 / 13.11 |
| Downstream reconstruction, adversarial 40% (job 10), Chamfer | Tukey-WGM / Tukey-Mean vs coordinate median | MASt3R 6.50 / 6.26 vs 7.02; DUSt3R 7.70 vs 8.19; VGGT 4.43 vs 4.44 |
| Natural downstream reconstruction, VGGT (job 13B, 12 hard scenes), Chamfer | Aniso-MCD-Tukey-WGM vs coordinate median | world points 6.17 vs 6.92; depth + camera 5.98 vs 6.61; better on 11/12 scenes, Wilcoxon p = 0.0010; F@5cm +2.35 / +2.45 pp |
| Natural downstream reconstruction, MASt3R / DUSt3R (job 13B), Chamfer | Aniso-MCD-Tukey-WGM vs coordinate median | 10.27 vs 9.94 and 12.24 vs 12.39, not significant: parity, no win. Raw pointmap error is slightly worse (+0.80 / +1.01 cm). |
| Fast variants, natural VGGT downstream (job 13B) | fast_skip_aniso_mean vs coordinate median | 6.89 vs 6.92 and 6.65 vs 6.61: the fast skip variant does not keep the VGGT downstream win |
| Speed (job 13, 512x384, GPU) | compiled_full_wgm | 3.42 / 6.71 / 9.80 ms at N = 5 / 10 / 20 views; job-12 fast Aniso-MCD-WGM about 96 ms at N = 10; coordinate median (sort) 0.49 ms |
| Fast anisotropic runtime (job 12), N = 10 full image | fast vs original chunked | 84.96 ms vs 1554.85 ms. Correctness: median absolute difference at most about 2.4e-7; 4 of 48 rows have any difference above 1e-4, none above 1e-3 |
| Breakdown under growing outliers (job 6b) | | confidence mean / WGM break down near outlier magnitude 1e1; original GWGM / CGM at 1e50-1e300; coordinate median, TC-GWGM and Aniso-MCD-Tukey are not captured up to 1e300 |
| Interpretability (job 14), per-view hallucination AUROC | ours (anisotropic metric) | TUM: MASt3R 0.893, DUSt3R 0.865, VGGT 0.990. 7-Scenes stride 20: 0.932 / 0.890 / 0.981. Across groups the best of ours ranges from 0.72 (DUSt3R dynamic) to 0.996. A residual-to-coordinate-median baseline is comparable (TUM 0.902 / 0.877 / 0.992), so this is a useful signal but not specific to our estimator. |
| Biological applications (job 15) | all aggregators | C3VDv2: all methods within about 0.08 mm (parity). Straw3D: reconstructed volume vs ground truth r = 0.85-0.905; Tukey-WGM slightly worse than the median on MASt3R and VGGT accuracy. No method-specific biological finding. |

Summary: the robust estimators win clearly under adversarial contamination. On
natural scenes they improve VGGT downstream reconstruction, are at parity for
MASt3R and DUSt3R, and the biological applications are at parity.

## Citation

If you use this code, please cite:

```bibtex
@article{ali_gated_robust_aggregation,
  title   = {Gated Robust Aggregation of Neural Pointmaps},
  author  = {Ali, Sarwan},
  year    = {2026},
  note    = {Citation details to be added}
}
```

## License

MIT License. See [LICENSE](LICENSE).
