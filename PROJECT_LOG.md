# Project Log: Gated Robust Aggregation of Neural Pointmaps

A complete narrative record of the research project: goals, what was tried,
what worked, what failed, and why. Written so a new collaborator can pick up
the work without prior context. Every quantitative claim below was
independently validated (see results/VALIDATION_LOG.md for the raw ledger);
numbers were never taken on trust from the theory-generation assistant.

Roles: a human PI directs the project; an autonomous research agent acts as
decision-maker and independent validator; a separate LLM (the "theory engine")
is used only to PROPOSE theory and method, and every output is checked
numerically before being believed.

---

## 1. Goal

Produce a novel paper with BOTH a novel theoretical contribution and a novel
method contribution, where the method beats recent state-of-the-art baselines
and is backed by rigorous theory plus high-quality empirics. Domain: robust
aggregation/fusion of 3D pointmaps predicted by feed-forward neural
reconstruction models (MASt3R, DUSt3R, VGGT).

## 2. Final outcome (what the paper says)

Title: "Gated Robust Aggregation of Neural Pointmaps".

METHOD: a Core-Gated Median (CGM) aggregator, and its simpler sibling GWGM
(Gated Weighted Geometric Median). Both are Euclidean robust estimators: an
unweighted geometric-median anchor (50% breakdown), a MAD-based agreement gate
layered on the neural confidences, and a weighted geometric median. CGM adds a
density-mode anchor plus an inflation-immune core-ball scale.

THEORY: a scale-inflation / capture analysis. The data-driven MAD scale can be
adversarially inflated near the breakdown point, opening an intermediate-
separation "hazard band" whose peak moves outward as contamination grows. CGM's
core-ball scale is provably immune to this inflation. Supported by a breakdown-
point result, a bounded-influence result, and a translation / convex-hull
ceiling that keeps the estimator bias finite everywhere.

EMPIRICS: on 7-Scenes (GT poses), TUM-RGBD (independent dataset), across three
backbones (MASt3R metric, DUSt3R, VGGT), the gated estimators cut fusion error
~60-66% vs the confidence-mean under adversarial contamination, beat Huber/Tukey
M-estimators decisively, and edge the coordinate-median in the coherent-cluster
regime; CGM's margin over GWGM grows with cluster separation.

## 3. Research arc: what was tried, what worked, what failed

This project pivoted several times. The honest history matters: most early
theory candidates were FALSIFIED by our own numerical checks. Keeping the dead
ends here prevents anyone from re-walking them.

### Phase A - Manifold / hyperbolic embedding theory (ABANDONED)

- Candidate 1: product-manifold distortion separation for tree+Euclidean data.
  Result: DEAD. Pure hyperbolic embeds trees at ~1+eps; Euclidean stayed
  competitive with the product at feasible depths; the Omega(D) lower bound was
  not demonstrable at our scale; and it overlapped prior work (Gu 2018, Sala
  2018). (RUN 1-2)
- Candidate 2: a spiking-network rate bound. DEAD (retracted, dimensionally
  broken).
- Candidate 3: sparse Mobius aggregation stability in the Poincare ball. The
  INEQUALITY held numerically, but the theory engine's elegant "C=1 exact
  two-point reduction" proof was FALSE: it assumed gyro-barycenter
  associativity, which we measured to be violated (~10% residual). (RUN 3-4)
- Corrected form (Frechet mean, Sturm/Bacak non-expansiveness): the bound
  d(m(a),m(a_S)) <= sqrt(1-s)*Delta is TRUE and hand-verified, but it is a two-
  line corollary of known results -> NOT novel enough alone. (RUN 5)
- "Curvature-explicit" gap theorem with a c*Delta^2 <= 27 threshold: the "27"
  turned out to be a Poincare-embedding numerical ARTIFACT, not a theorem. In
  CAT(0), squared distance has a curvature-free 2-strong-convexity floor, so the
  claimed divergence cannot happen. The theory engine re-fabricated the same
  wrong degradation twice when pressed. DROPPED entirely. (RUN 29, 32)

Key lesson from Phase A: the theory engine repeatedly conflated EXTRINSIC
(coordinate) blow-up near the ball boundary with INTRINSIC (geodesic, diameter-
normalized) behaviour, producing bounds that exploded (cosh^(N-1), sinh(R))
where reality was bounded/shrinking. Every such claim was caught by a direct
numerical scan before it entered the paper.

### Phase B - The real, deployed operator is EUCLIDEAN (PIVOT)

A careful audit of the deployed code showed the headline aggregator is a
EUCLIDEAN robust estimator (unweighted geometric-median init, MAD gate, weighted
geometric median). The hyperbolic exp/log machinery was only ever exercised by
an experimental variant that never won. A controlled curvature ablation
confirmed the hyperbolic embedding does NO measurable work at the operating
scale (points sit near the ball centre, geometry is effectively Euclidean):
Euclidean gate == hyperbolic gate to four decimals. So all manifold/curvature
theory was DROPPED and the paper was reframed around correct Euclidean robust
statistics. (RUN 30)

### Phase C - Downstream de-risking (what made the method real)

- Synthetic falsification gates (two independent designs, sphere vs Poincare,
  agreement vs confidence weights) agreed: in CLEAN data dense averaging is
  best; under heavy-tailed outlier contamination the sparse/gated estimator
  wins. This set the honest, scoped claim: a ROBUSTNESS advantage, not a
  universal one. (RUN 13-14)
- Real MASt3R pointmaps: a naive "residual-to-cluster" metric was CONFOUNDED
  (it structurally rewards the centroid and penalizes a correct outlier-
  rejecting estimator). Fixed with leave-one-view-out (LOVO) cross-validation
  against a held-out view as pseudo-ground-truth. (RUN 15-16)
- Two threat models mattered: with REALISTIC (low-confidence) outliers even the
  plain confidence gate wins +24-36%; with ADVERSARIAL (high-confidence-spoofed)
  outliers the confidence gate FAILS (top-s selects the outliers). The fix was
  an agreement gate (weight by distance to a robust consensus), which restored
  the win (+39-44%) and became the method-defining ingredient. (RUN 16-17)
- Absolute GT-pose benchmark (7-Scenes): agreement-gated aggregation held error
  ~flat under adversarial contamination while dense fusion degraded 45-49%; a
  measured ~5% MASt3R depth-scale correction was found and applied (metric MASt3R
  is not perfectly GT-scaled). (RUN 18-19)

### Phase D - Beating the SIMPLE robust baseline (the hard part)

- Against the coordinate-wise median, gated aggregation was only ~TIED (RUN 24-
  26). This is what "novel method that beats SOTA" really required us to crack.
- A correlated-noise (non-diagonal covariance) experiment where the geometric
  median should provably beat the coordinate median: the theory engine's own
  synthetic model was DIAGONAL (optical-axis covariance) and could not show its
  own effect; fixing it to a genuinely slanted covariance gave a decisive +22%.
  But on REAL 7-Scenes ray-correlated data the effect REVERSED (ray directions
  are near-common within a local cluster -> common-mode, not cross-coordinate).
  So the ray-correlation SOTA story was FALSIFIED on real data and dropped as a
  negative control. (RUN 27-28)
- The genuine, defensible win came from the COHERENT-CLUSTER regime (a subset of
  views agree on a WRONG location, same tightness as inliers, magnitude-
  inseparable). There redescending M-estimators (Huber/Tukey) get CAPTURED by
  the ghost cluster and blow up, while the gated geometric median (50% breakdown
  anchor) stays on truth. This exposed the MAD-inflation mechanism and motivated
  CGM. (RUN 31-38)


## 4. One-glance summary

- Euclidean gated geometric median (GWGM) and Core-Gated Median (CGM).
- The agreement gate (distance-to-consensus) as the robustness mechanism.
- Unweighted geometric-median anchor for a 50% breakdown point.
- CGM's density-mode anchor + core-ball scale to escape MAD inflation.
- Sturm/Bacak sqrt(1-s) subsampling stability (as supporting, not headline).
- LOVO cross-validation and GT-pose absolute benchmarks as honest metrics.
- Cross-dataset (7-Scenes, TUM) and cross-backbone (MASt3R, DUSt3R, VGGT) reps.


## 5. Key numbers (validated, for quick reference)

7-Scenes, mean median 3D error (m), clean / adv-0.2 / adv-0.4:
  dense_mean  0.105 / 0.292 / 0.344
  huber       0.106 / 0.202 / 0.299
  tukey       0.107 / 0.198 / 0.310
  coord_med   0.108 / 0.113 / 0.125
  geomedian   0.110 / 0.154 / 0.232
  gwgm (ours) 0.110 / 0.111 / 0.116
  cgm  (ours) 0.114 / 0.114 / 0.117
GWGM cut vs dense: ~62% (adv0.2), ~66% (adv0.4). Huber/Tukey degrade badly
under adversarial contamination. On clean data all methods within a few %.

Controlled coherent-cluster study, p=0.4, widest gap (median 3D err):
  dense 0.061, thresh 0.060, topk 0.060, huber 0.056, tukey 0.055,
  coord 0.027, geomedian 0.026, gwgm 0.021, CGM 0.015.
CGM's margin over GWGM GROWS with cluster separation (inflation-immunity).

TUM-RGBD (independent), adv-0.4, mean over 3 seqs (median L2, m):
  MASt3R: dense 0.310 -> GWGM 0.050 / CGM 0.051 (~6x).
  VGGT:   dense 0.211 -> GWGM 0.017 / CGM 0.017 (~12x).

Efficiency (ms/call, ~2000 clusters): dense 0.01, gwgm 1.25, ransac 4.31,
cgm 5.03. CGM ~ RANSAC cost, ~4x GWGM (core-radius is O(N^2), subsampled).

## 6. How to reproduce

Environment (module + venv):
  source <conda>/etc/profile.d/conda.sh && conda activate base
  source <project>/venv_mast3r/bin/activate
  (torch 2.8.0+cu128; mast3r/dust3r/vggt repos under ext/ or the scratch WS)

Scheduling: use sbatch for heavy GPU jobs (never the login node). Lightweight
vectorized NumPy checks (<=60k points) and text parsing run fine on login.
GPU cache: set HF_HOME to node-local /tmp inside batch jobs.

Typical pipelines (see code/ and the .sbatch files):
  - Synthetic robust-statistics checks: code/*_check.py, gate_theory.py,
    thm1_*.py, lemma1_ceps*.py, const_fit.py, aniso_*.py, cluster_outlier.py,
    geom_vs_coord.py, robust_corr.py  (login-node NumPy, deterministic).
  - Aggregators (the methods themselves): code/aggregators.py defines dense,
    coord_med, huber, tukey, geomedian, gwgm, cgm, thresh, topk.
  - Real-data benches: code/sota_bench*.py (7-Scenes), code/*tum*.py (TUM),
    code/vggt_*.py (VGGT), driven by the matching .sbatch files.
  - Aggregation of per-scene JSON into paper tables: code/agg_*.py.
  - All raw results land in results/*.json and results/<subdir>/*.json.

