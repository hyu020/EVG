# EVG: Exposure-Visibility Geometry

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

`evg` is a Python package for **Exposure-Visibility Geometry (EVG)** in DNA methylation and epigenetic clock studies. It implements cross-fitted quadratic U-statistics, clock subspace visibility bounds, missing-probe conditional reconstruction bias decomposition, and family-clustered longitudinal mixed-effects models.

The package works either directly on sample-by-CpG beta matrices or downstream of [MethylOmni](https://github.com/hyu020/MethylOmni) sample-by-clock score tables, and complements the [DEVCLOCK](https://github.com/hyu020/DEVCLOCK) calibration and reference-projection toolkit.

## Overview

`evg` is organized into four modules:

- **`evg.core`**: Frisch–Waugh–Lovell covariate residualization (`make_piece`, `family_split`), Woodbury factor-plus-diagonal covariance metrics (`FactorMetric`), cross-fitted quadratic U-statistics (`crossfit_engine`, `total_information`), linear clock projection (`clock_visibility`), bin-matched annotation enrichment (`stratified_enrichment`), directional cosine alignment (`crossfit_alignment`, `memory_projection`), and simultaneous Wald-ellipsoid equivalence bounds (`subspace_equivalence`).
- **`evg.subspace`**: Score-space multi-clock portfolio analysis (`ClockPortfolioMetric`, `clock_score_visibility`) with full within-cohort residual covariance leave-one-cohort-out (LOCO) inference, and multi-metric candidate-locus decomposition (`candidate_subspace_decomposition`) across correlation-aware Mahalanobis, Schur-complement incremental block, effective-dimension ($d_{\mathrm{eff}}$) balanced, and diagonal metrics.
- **`evg.reconstruction`**: Closed-form missing-probe conditional-mean reconstruction slope bias and Schur conditional information loss (`predicted_reconstruction_bias`).
- **`evg.longitudinal`**: Concentrated Gaussian family random-intercept likelihood (`FamilyLikelihood`) for exponential relaxation kinetics and linear exposure-by-age interaction models, paired with DerSimonian–Laird and REML + modified Hartung–Knapp–Sidik–Jonkman (`mHKSJ`) meta-analysis (`dl_and_reml_mhksj_1d`).

## Installation

Install from a local clone:

```bash
pip install -e .
```

To include optional dependencies for interactive notebooks and plotting:

```bash
pip install -e ".[analysis]"
```

Using Conda:

```bash
conda env create -f environment.yml
conda activate evg
```

Using Docker:

```bash
docker build -t evg .
docker run --rm evg
```

## Quick Start

```python
import numpy as np
from evg import (
    make_piece,
    family_split,
    pooled_sigma,
    FactorMetric,
    crossfit_engine,
    total_information,
    clock_visibility,
    predicted_reconstruction_bias,
)

# 1. Split a cohort along family boundaries and residualize covariates
splits = family_split(
    "CohortA", B_target, x_exposure, Z_covariates, family_ids, n_splits=2, seed=42
)
sigma = pooled_sigma(splits)
metric = FactorMetric(sigma)

# 2. Estimate unbiased cross-fitted quadratic exposure information
cf = crossfit_engine(splits, metric, n_draw=1000, mode="permutation", W=w_clock[:, None], seed=42)
info = total_information(cf)
print(f"V_total = {info['estimate']:.4f} (P = {info['p_perm_one_sided']:.4g})")

# 3. Project a linear clock weight vector onto the cross-split operator
vis = clock_visibility(cf, metric, w_clock[:, None])
print(f"V_S(w) = {vis['V_S']['estimate']:.5f}, rho_S = {vis['rho_S']['estimate']:.3f}")

# 4. Evaluate missing-probe reconstruction slope bias using an independent reference
ref_piece = make_piece("Reference", B_ref, x_ref, Z_ref)
ref_metric = FactorMetric.fit(ref_piece.Br, rank=15, shrinkage=0.15)
target_piece = make_piece("Target", B_target, x_exposure, Z_covariates, clusters=family_ids)
bias = predicted_reconstruction_bias(w_clock, target_piece.delta(), ref_metric, missing_mask)
print(f"True slope = {bias['true_slope']:+.4f}, predicted bias = {bias['predicted_bias']:+.4f}")
```

## Score-Space Analysis with MethylOmni

When clocks are computed in R with `MethylOmni::compute_clocks()`, export the sample-by-clock score matrix via `MethylOmni::export_evg_inputs()` and pass the cohort score matrices to `clock_score_visibility()`:

```python
from evg import ClockPortfolioMetric, clock_score_visibility

ref_metric = ClockPortfolioMetric.fit(reference_score_matrices, clock_names=clock_ids, shrinkage=0.10)
res = clock_score_visibility(
    cohort_scores=cohort_score_matrices,
    cohort_exposures=cohort_exposures,
    cohort_covariates=cohort_covariates,
    cohort_clusters=cohort_families,
    metric=ref_metric,
    n_boot=2000,
)
print(f"Subspace energy V_S = {res['V_S']:+.4f}, LOCO slope = {res['LOCO_meta']['estimate']:+.4f}")
```

## Documentation and Tutorials

- [Bioconductor-Style User Guide (Markdown)](docs/EVG_User_Guide.md)
- [Bioconductor-Style Vignette (R Markdown)](vignettes/EVG.Rmd)
- [End-to-End Jupyter Notebook Tutorial](notebooks/EVG_Workflow_Tutorial.ipynb)
- [Synthetic Quickstart Script](examples/quickstart_synthetic.py)
- [Monte Carlo Statistical Calibration Benchmark](examples/benchmark_calibration.py)

## Testing

Run the test suite with `unittest` or `pytest`:

```bash
python -m unittest discover -s tests -v
```

## Citation and License

Please see [CITATION.cff](CITATION.cff) for citation metadata. Distributed under the [MIT License](LICENSE).
