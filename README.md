# hltgeo

A lightweight PyTorch library for anisotropic robust aggregation of multi-view 3D point sets.

## Overview

`hltgeo` fuses noisy multi-view 3D candidate coordinates `X [M, N, 3]` with optional positive confidence weights `w [M, N]` into robust 3D estimates `[M, 3]` while resisting simultaneous position and confidence corruption.

### Included Estimators

- **Anisotropic 50%-core MCD estimators:**
  - `aniso_mcd_tukey_wgm` — strict 50%-core Minimum Covariance Determinant (MCD) Mahalanobis residuals, compactly supported Tukey biweight gate, median-capped confidences, weighted geometric median fusion.
  - `aniso_mcd_tukey_mean` — same anisotropic gate with weighted mean fusion.
  - `aniso_mcd_ft_wgm` / `aniso_mcd_ft_mean` — flat-top redescending gate variants.
  - `fast_skip_aniso_wgm` / `fast_skip_aniso_mean` — accelerated variants with closed-form 3x3 symmetric eigendecomposition and optional agreement skip.
- **Isotropic & classical baselines:**
  - `tc_gwgm`, `core_ft_mean`, `unweighted_gm`, `wgm`, `coord_median`, `conf_mean`, `huber`, `ransac`, `gwgm_orig`, `cgm_orig`.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
import numpy as np
from hltgeo import aggregate

rng = np.random.default_rng(0)
M, N = 1024, 8
X = rng.normal(0.0, 0.02, size=(M, N, 3)).astype(np.float32)
w = rng.uniform(0.5, 2.0, size=(M, N)).astype(np.float32)

# Inject a corrupted candidate with high confidence
X[:, 0, :] += 5.0
w[:, 0] = 1e4

fused = aggregate(X, w, method="aniso_mcd_tukey_wgm")
print(fused.shape)  # (1024, 3)
```

Run the runnable example:

```bash
python examples/minimal_example.py
```

## Running Tests

```bash
pytest -q
```

## License

MIT License. See `LICENSE` for details.
