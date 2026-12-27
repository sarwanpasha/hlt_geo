"""Unit tests for the hltgeo aggregators (CPU, a few seconds)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hltgeo  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"))
from minimal_example import make_multiview_pointmaps  # noqa: E402


def _errors(est, gt):
    return np.linalg.norm(est - gt, axis=1)


@pytest.mark.parametrize("method", hltgeo.METHODS)
def test_output_shape_and_finite(method):
    X, w, gt = make_multiview_pointmaps(n_pixels=300, n_views=8, seed=1)
    est = hltgeo.aggregate(X, w, method=method, device="cpu")
    assert est.shape == (300, 3)
    assert np.isfinite(est).all()


def test_clean_inliers_are_recovered():
    X, w, gt = make_multiview_pointmaps(n_pixels=500, n_views=8, outlier_frac=0.0, seed=2)
    est = hltgeo.aggregate(X, w, method="aniso_mcd_tukey_wgm", device="cpu")
    assert _errors(est, gt).mean() < 0.02


def test_robust_to_minority_outliers():
    X, w, gt = make_multiview_pointmaps(n_pixels=2000, n_views=10, outlier_frac=0.3, seed=3)
    ours = _errors(hltgeo.aggregate(X, w, method="aniso_mcd_tukey_wgm", device="cpu"), gt).mean()
    mean = _errors(hltgeo.aggregate(X, w, method="conf_mean", device="cpu"), gt).mean()
    assert ours < mean


def test_default_confidence():
    X, w, gt = make_multiview_pointmaps(n_pixels=200, n_views=6, seed=4)
    est = hltgeo.aggregate(X, method="coord_median", device="cpu")
    assert est.shape == (200, 3)


def test_unknown_method_raises():
    X, w, gt = make_multiview_pointmaps(n_pixels=10, n_views=5)
    with pytest.raises(ValueError):
        hltgeo.aggregate(X, w, method="does_not_exist", device="cpu")


def test_compiled_full_wgm_eager_matches_shape():
    import torch
    X, w, gt = make_multiview_pointmaps(n_pixels=200, n_views=8, seed=5)
    f = hltgeo.compiled_full_wgm(device="cpu", compile=False)
    out = f(torch.tensor(X), torch.tensor(w)).numpy()
    assert out.shape == (200, 3)
    assert np.isfinite(out).all()
