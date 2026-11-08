# EVG: Exposure-Visibility Geometry for DNA Methylation and Epigenetic Clocks

**Version:** 1.0.1  
**Author:** Huichuan Yu (`yuhch5@mail.sysu.edu.cn`), The Sixth Affiliated Hospital, Sun Yat-sen University  
**License:** MIT

## Overview

`EVG` (`evg`) is a statistical Python package for quantifying how biological or environmental exposures distribute across high-dimensional DNA methylation arrays and composite epigenetic clocks. It provides closed-form estimators and finite-sample inference across five modules:

* **Cross-Fitted Quadratic Information (`evg.core`):** Eliminates the positive plug-in variance bias $\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\boldsymbol{\Omega}_n) > 0$ of naive quadratic forms by evaluating U-statistics across statistically independent cohorts or family-disjoint sample splits (`make_piece`, `family_fold_assignments`, `family_split`, `FactorMetric`, `crossfit_engine`, `total_information`, `clock_visibility`, `stratified_enrichment`, `crossfit_alignment`, `memory_projection`, `subspace_equivalence`).
* **Score-Space Portfolio & Candidate Subspace Analysis (`evg.subspace`):** Evaluates multi-clock portfolio visibility (`ClockPortfolioMetric`, `clock_score_visibility`) with leave-one-cohort-out (LOCO) projections under within-cohort family-clustered (`CR1`) or heteroskedasticity-consistent (`HC3`) slope covariances, alongside Mahalanobis, Schur-complement incremental, and $d_{\mathrm{eff}}$-balanced candidate block decompositions (`candidate_subspace_decomposition`).
* **Missing-Probe Reconstruction Bias (`evg.reconstruction`):** Computes the exact expected exposure-slope shift $-\mathbf{w}_M^\top \mathbf{r}_M$, Schur conditional information loss $\Delta I_{M|O}$, and Cauchy–Schwarz bias envelope (`predicted_reconstruction_bias`) when required probes are reconstructed from observed array probes under a reference covariance metric.
* **Longitudinal Family Mixed-Effects Kinetics (`evg.longitudinal`):** Concentrates Gaussian family random-intercept likelihoods (`FamilyLikelihood`, ML and REML) for linear exposure-by-age interaction models and direct exponential relaxation trajectories $\beta_0 x e^{-\lambda t}$.
* **Cross-Language Bundle I/O (`evg.io`):** Loads and validates sample-aligned score tables, complete linear clock weights, and missingness masks exported by `MethylOmni::export_evg_inputs()` (`read_methylomni_bundle`).

---

## Companion Ecosystem

`EVG` operates alongside the `MethylOmni` R package ecosystem and `DEVCLOCK`:

* **[MethylOmni](https://github.com/hyu020/MethylOmni) (v0.4.1):** Unified R biomarker engine (`compute_clock_v2()`, `compute_clocks_v2()`, `export_evg_inputs()`) with 71 epigenetic clocks.
* **[MethylOmniData](https://github.com/hyu020/MethylOmniData) (v0.4.0):** Companion reference weight and training covariance tables.
* **[DEVCLOCK](https://github.com/hyu020/DEVCLOCK) (v2.0.2):** Cross-platform CABRP clock scoring, split-conformal interval calibration, domain-shift analysis, and longitudinal kinetics.

---

## Installation

### Standard Python Installation

```bash
git clone https://github.com/hyu020/EVG.git
cd EVG
pip install -e ".[analysis]"
```

### Conda Environment

```bash
conda env create -f environment.yml
conda activate evg
```

### Docker Container

```bash
docker build -t evg:1.0.1 .
docker run --rm evg:1.0.1
```

---

## Quickstart and MethylOmni Integration

Run the end-to-end synthetic workflow:

```bash
python examples/quickstart_synthetic.py
```

When bridging from [`MethylOmni`](https://github.com/hyu020/MethylOmni) in R (`export_evg_inputs()`), load the exported directory with `read_methylomni_bundle()`:

```python
from evg import read_methylomni_bundle, make_piece

bundle = read_methylomni_bundle("evg_inputs")
scores = bundle["scores"]          # (n x K) native clock outputs
exposure = bundle["exposure"]      # (n,) sample-aligned exposure vector

# For probe-space analysis on observed probes:
piece = make_piece(
    "CohortA",
    bundle["B_observed"],
    exposure,
    bundle["covariates"],
    clusters=bundle["clusters"],
    sample_ids=bundle["sample_ids"],
)
```

---

## Documentation and Tutorials

* **User Guide:** [`docs/EVG_User_Guide.md`](docs/EVG_User_Guide.md)
* **Methods and Statistical Assumptions:** [`docs/methods_and_assumptions.md`](docs/methods_and_assumptions.md)
* **Bioconductor-Style Vignette:** [`vignettes/EVG.Rmd`](vignettes/EVG.Rmd)
* **Executed Jupyter Tutorial:** [`notebooks/EVG_Workflow_Tutorial.ipynb`](notebooks/EVG_Workflow_Tutorial.ipynb)
* **R Bridge Script:** [`examples/methylomni_bridge_example.R`](examples/methylomni_bridge_example.R)
* **Monte Carlo Calibration Benchmark:** [`examples/benchmark_calibration.py`](examples/benchmark_calibration.py)

---

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If you use `EVG` in your research, please cite:

> Yu, H. (2026). *EVG: Exposure-Visibility Geometry for DNA Methylation and Epigenetic Clocks* (Version 1.0.1). GitHub: https://github.com/hyu020/EVG.
