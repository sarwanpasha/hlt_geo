# Gated Robust Aggregation of Neural Pointmaps

Code and experimental results for a robust-aggregation method for fusing 3D
pointmaps predicted by feed-forward neural reconstruction models (MASt3R,
DUSt3R, VGGT).

The method is a **Core-Gated Median (CGM)** aggregator (and its simpler sibling
**GWGM**, Gated Weighted Geometric Median): a Euclidean robust estimator that
combines an unweighted geometric-median anchor (50% breakdown point), a MAD-based
agreement gate on top of the network confidences, and a weighted geometric
median. CGM additionally uses a density-mode anchor and an inflation-immune
core-ball scale to escape the adversarial scale-inflation failure mode of
data-driven robust scales.

## Repository layout

- `code/` - all experiment scripts.
  - `aggregators.py` - the estimators (dense, coord-median, Huber, Tukey,
    geometric median, GWGM, CGM, confidence-threshold, top-k).
  - `*_check.py`, `gate_theory.py`, `thm1_*.py`, `lemma1_ceps*.py`,
    `const_fit.py`, `aniso_*.py`, `cluster_outlier.py`, `geom_vs_coord.py`,
    `robust_corr.py` - synthetic / theory-validation scripts (CPU NumPy).
  - `sota_bench*.py`, `*tum*.py`, `vggt_*.py` - real-data benchmarks.
  - `agg_*.py` - aggregate per-scene results into tables.
  - `*.sbatch` - Slurm job scripts.
- `results/` - all measured outputs (`*.json`, `*.txt`) plus:
  - `VALIDATION_LOG.md` - the run-by-run ledger (every experiment, including
    the honest negative results and dead ends).
- `PROJECT_LOG.md` - narrative overview: goals, what worked, what failed, and
  how to reproduce.

## Reproducing

See `PROJECT_LOG.md` section 6. In brief: activate a PyTorch environment
(torch 2.8 + CUDA), run the synthetic checks directly with Python, and submit
the real-data benchmarks with the provided Slurm scripts. Heavy jobs must go
through the scheduler, not an interactive login node.

## Notes

- All numbers in the results and the paper are measured, never fabricated.
- Absolute filesystem paths, usernames, host names, account names, and IP
  addresses have been replaced with placeholders such as `<PROJECT_ROOT>`,
  `<USER>`, `<ACCOUNT>`, `<HOST>`, and `<IP>`. Set these to your own values
  before running.
