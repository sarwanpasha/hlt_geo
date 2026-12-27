#!/usr/bin/env python3
"""Minimal example: robust aggregation of multi-view neural pointmaps.

Synthesizes a small multi-view pointmap problem on the CPU (no downloads, a few
seconds): every pixel is observed by N views; most views give a noisy estimate
of the true 3D point, a minority of views "hallucinate" the point somewhere
else, and the network confidence of those hallucinated views is often high.
We fuse the views with the proposed Aniso-MCD-Tukey-WGM aggregator and compare
with the coordinate-wise median and the confidence-weighted mean.

Run from the repository root:
    python examples/minimal_example.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hltgeo  # noqa: E402


def make_multiview_pointmaps(n_pixels=4000, n_views=10, outlier_frac=0.3, seed=0):
    """Return candidates X [M, N, 3], confidences w [M, N], ground truth [M, 3]."""
    rng = np.random.default_rng(seed)
    # Ground-truth surface: a smooth wavy patch in front of the camera.
    u, v = rng.uniform(-1, 1, n_pixels), rng.uniform(-1, 1, n_pixels)
    gt = np.stack([u, v, 2.0 + 0.3 * np.sin(3 * u) * np.cos(2 * v)], axis=1)

    # Inlier views: small anisotropic noise (depth noisier than lateral).
    noise = rng.normal(size=(n_pixels, n_views, 3)) * np.array([0.01, 0.01, 0.03])
    X = gt[:, None, :] + noise
    w = rng.uniform(1.0, 3.0, size=(n_pixels, n_views))

    # Outlier views: displaced along a random direction, often with high confidence.
    is_out = rng.random((n_pixels, n_views)) < outlier_frac
    direction = rng.normal(size=(n_pixels, n_views, 3))
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    magnitude = rng.uniform(0.3, 1.5, size=(n_pixels, n_views, 1))
    X = np.where(is_out[..., None], gt[:, None, :] + direction * magnitude, X)
    w = np.where(is_out & (rng.random((n_pixels, n_views)) < 0.5), rng.uniform(3.0, 6.0, w.shape), w)
    return X.astype(np.float32), w.astype(np.float32), gt


def main():
    t0 = time.time()
    X, w, gt = make_multiview_pointmaps()
    print(f"Synthetic pointmaps: {X.shape[0]} pixels x {X.shape[1]} views, ~30% hallucinated views")
    print(f"{'method':<24s}{'mean err':>10s}{'median err':>12s}{'p90 err':>10s}")
    for method in ["conf_mean", "coord_median", "aniso_mcd_tukey_wgm"]:
        est = hltgeo.aggregate(X, w, method=method, device="cpu")
        err = np.linalg.norm(est - gt, axis=1)
        print(f"{method:<24s}{err.mean():>10.4f}{np.median(err):>12.4f}{np.percentile(err, 90):>10.4f}")
    print(f"Elapsed: {time.time() - t0:.1f} s (CPU)")


if __name__ == "__main__":
    main()
