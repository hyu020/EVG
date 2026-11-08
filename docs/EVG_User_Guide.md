# EVG User Guide

- **Package**: `evg` (`evg-methylation`)
- **Version**: 1.0.1
- **Author**: Huichuan Yu (The Sixth Affiliated Hospital, Sun Yat-sen University; `yuhch5@mail.sysu.edu.cn`)
- **License**: MIT

---

## Table of Contents

1. [Overview and Scope](#1-overview-and-scope)
2. [Installation and Environment Setup](#2-installation-and-environment-setup)
3. [Data Representation and Input Contracts](#3-data-representation-and-input-contracts)
4. [Cross-Fitted Quadratic Information (`evg.core`)](#4-cross-fitted-quadratic-information-evgcore)
5. [Score-Space Portfolio and Candidate Subspace Analysis (`evg.subspace`)](#5-score-space-portfolio-and-candidate-subspace-analysis-evgsubspace)
6. [Missing-Probe Reconstruction Bias (`evg.reconstruction`)](#6-missing-probe-reconstruction-bias-evgreconstruction)
7. [Longitudinal Mixed-Effects Kinetics (`evg.longitudinal`)](#7-longitudinal-mixed-effects-kinetics-evglongitudinal)
8. [Function Reference Summary](#8-function-reference-summary)

---

## 1. Overview and Scope

`evg` implements the **Exposure-Visibility Geometry (EVG)** framework for analyzing how biological or environmental exposures distribute across DNA methylation arrays and composite epigenetic clocks. The package addresses four core analytical tasks:

1. **Unbiased quadratic signal estimation**: Eliminates the positive plug-in variance bias $\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\boldsymbol{\Omega}_n) > 0$ of naive quadratic forms by evaluating U-statistics across statistically independent cohorts or family-disjoint sample splits.
2. **Clock portfolio energy and held-out projections**: Estimates portfolio energy with a reference-whitened cross-cohort U-statistic and evaluates learned clock combinations in held-out cohorts. LOCO intervals are not simultaneous confidence bounds over every possible combination.
3. **Missing-probe conditional reconstruction bias**: Computes the exact slope bias $-\mathbf{w}_M^\top \mathbf{r}_M$ and Schur conditional information loss $\Delta I_{M|O}$ when a linear clock or regional score is reconstructed from an incomplete array platform via reference-conditioned ridge projection.
4. **Longitudinal relaxation kinetics**: Fits concentrated Gaussian family random-intercept likelihoods (ML and REML) for exponential decay $\beta_0 x e^{-\lambda t}$ and linear interaction models across cohorts with heterogeneous residual variances.

---

## 2. Installation and Environment Setup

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

## 3. Data Representation and Input Contracts

| Quantity | Expected Shape | Orientation & Identifier Contract |
| :--- | :--- | :--- |
| Methylation matrix `B` | `n x P` (`float`) | Rows are samples; columns are CpGs. Note that `MethylOmni` in R uses `P x n` (CpG-by-sample); use `MethylOmni::export_evg_inputs()` to transpose by explicit sample and probe IDs. |
| Clock score matrix `C` | `n x K` (`float`) | Rows are samples; columns are clocks in native or standardized units. |
| Exposure vector `x` | `(n,)` (`float`) | Scaled to the scientific unit of interest (e.g., per 5 years of parental age or per week of gestational age). |
| Covariate matrix `Z` | `n x q` (`float`) | Confounders and cell-type proportions. An intercept column is added automatically by `make_piece()`. |
| Family / cluster IDs | `(n,)` (`str` or `int`) | Arbitrary string or integer labels identifying related individuals (siblings, twins, or repeated family measures). |

### Handling Missing Covariates and Family Splits

`make_piece()` projects out covariates $\mathbf{Z}$ via rank-revealing SVD. To prevent a single missing entry from silently dropping an entire covariate column, `make_piece()` retains all covariate columns with missingness $\le$ `max_col_na_frac` (default `0.20`) and filters to complete-case rows (`missing_policy="drop_rows"`), keeping `B`, `x`, `clusters`, and `sample_ids` strictly aligned.

`family_split()` partitions unique family identifiers into disjoint folds before calling `make_piece()`, ensuring that relatives never straddle cross-fitting folds and automatically attaching the subsetted family labels to each returned `Piece`.

---

## 4. Cross-Fitted Quadratic Information (`evg.core`)

### Covariance Metric (`FactorMetric`)

`FactorMetric` represents the reference CpG covariance as a low-rank factor plus diagonal shrinkage matrix:

$$\boldsymbol{\Sigma}_\lambda = \mathbf{D}_s (\mathbf{F}\mathbf{F}^\top + \mathbf{D}_u)\mathbf{D}_s, \qquad \mathbf{F} \in \mathbb{R}^{P \times r},$$

and evaluates $\boldsymbol{\Sigma}_\lambda^{-1}$ in $O(P r^2)$ time via the Woodbury identity. To preserve finite-sample unbiasedness of quadratic forms, fit `FactorMetric` on an independent reference panel or an out-of-fold split:

```python
from evg import make_piece, family_split, FactorMetric, crossfit_engine, total_information

ref_piece = make_piece("RefPanel", B_ref, x_ref, Z_ref)
metric = FactorMetric.fit(ref_piece.Br, rank=20, shrinkage=0.15)

splits = family_split("TargetCohort", B_target, x_target, Z_target, family_ids, n_splits=2, seed=42)
engine = crossfit_engine(splits, metric, n_draw=1000, mode="bootstrap", seed=42)
tot = total_information(engine)
```

### Ratio and Cosine Identifiability under Weak Signals

Because cross-fitted quadratic energies $\hat{V}_{aa}, \hat{V}_{bb}, \hat{V}_{\text{total}}$ are unbiased, their point estimates can take negative values when the true signal is zero or near zero. In `clock_visibility()`, `stratified_enrichment()`, `crossfit_alignment()`, and `memory_projection()`:

- Unnormalized inner products and energies (`V_S`, `V_total`, `V_aa`, `V_bb`, `V_ab`, `annotation_energy`) are always reported on their signed, unclipped scale.
- Normalized ratios (`rho_S`, `cosine`, `gamma_t_point`, `share_of_total`) require at least 20 bootstrap draws, at least 97.5% positive finite denominator draws, and a positive lower 2.5% denominator quantile. Otherwise the estimate and interval are NaN with `identifiable=False`. A finite algebraic `point_ratio` and signed energies remain available. Permutation draws do not establish denominator precision.

---

## 5. Score-Space Portfolio and Candidate Subspace Analysis (`evg.subspace`)

### Multi-Clock Portfolio Visibility (`clock_score_visibility`)

For $K$ clocks evaluated across $M \ge 2$ cohorts, let $\mathbf{G}_{\text{reg}} = (1-\gamma)\mathbf{G}_{\text{ref}} + \gamma \mathbf{I}_K$ denote the regularized reference correlation matrix. By the Cauchy–Schwarz inequality, every linear clock combination $\mathbf{c}^\top \mathbf{C}$ with unit reference variance ($\mathbf{c}^\top \mathbf{G}_{\text{reg}} \mathbf{c} = 1$) has exposure slope bounded by $\sqrt{V_S(\gamma)} = \|\mathbf{G}_{\text{reg}}^{-1/2}\boldsymbol{\delta}_C\|_2$.

`clock_score_visibility()` computes:
1. The unbiased cross-cohort U-statistic $\hat{V}_S(\gamma)$ and its cluster-bootstrap confidence interval;
2. The whitened first principal component (`PC1_meta`) slope;
3. Leave-one-cohort-out (`LOCO_meta`) out-of-sample clock-combination slopes $\hat{\mathbf{u}}_{-m}^\top \hat{\boldsymbol{\eta}}_m$, with standard errors derived from the **full within-cohort slope covariance** (CR1 for families, HC3 otherwise) $\hat{\mathbf{u}}_{-m}^\top \hat{\boldsymbol{\Omega}}_m \hat{\mathbf{u}}_{-m}$ and pooled via DerSimonian–Laird and REML–mHKSJ.

### Candidate Subspace Decomposition (`candidate_subspace_decomposition`)

For candidate CpG sets containing both multi-probe differentially methylated regions (DMRs) and isolated singletons, `candidate_subspace_decomposition()` evaluates cross-cohort signal energy under:
- **Mahalanobis metric** $\mathbf{C}_{\text{reg}}^{-1}$ and the Schur-complement incremental block energy $\Delta V_{\text{Mahal}} = V_{\text{all}} - V_{-B}$;
- **Effective-dimension ($d_{\mathrm{eff}}$) block-balanced metric**, weighting a correlated block of size $B$ by $d_{\mathrm{eff}} / B$ where $d_{\mathrm{eff}} = (\sum \lambda_i)^2 / \sum \lambda_i^2$;
- **Unwhitened diagonal metric**, accompanied by cohort jackknife SEs and LOCO stability ranges.

---

## 6. Missing-Probe Reconstruction Bias (`evg.reconstruction`)

`predicted_reconstruction_bias(w, delta, metric, missing)` evaluates the exact expected slope shift when missing probes $M$ are imputed from observed probes $O$ under $\boldsymbol{\Sigma}_\lambda$:

- `true_slope`: Full-array slope $\mathbf{w}^\top \boldsymbol{\delta}$;
- `predicted_bias`: Closed-form bias $-\mathbf{w}_M^\top \mathbf{r}_M$;
- `predicted_slope`: Reconstructed slope $\mathbf{w}^\top \boldsymbol{\delta} - \mathbf{w}_M^\top \mathbf{r}_M$;
- `coherent_fraction`: Fraction of missing-probe exposure energy explained by observed probes, $1 - \|\mathbf{r}_{z,M}\|_2^2 / \|\boldsymbol{\delta}_{z,M}\|_2^2$;
- `delta_I_M_given_O`: Conditional missing-probe information loss $\Delta I_{M|O} = \mathbf{r}_M^\top \boldsymbol{\Sigma}_{\lambda,M|O}^{-1} \mathbf{r}_M$;
- `schur_cs_bias_bound`: Worst-case Cauchy–Schwarz envelope $\sqrt{v_{M|O}\,\Delta I_{M|O}}$.

---

## 7. Longitudinal Mixed-Effects Kinetics (`evg.longitudinal`)

`FamilyLikelihood` provides exact concentrated Gaussian ML and REML estimation for family-clustered longitudinal data:

```python
from evg import FamilyLikelihood

# Linear exposure-by-age interaction model (REML)
model_lin = FamilyLikelihood(Z, y, x, age, groups, cohort, linear=True)
fit_lin = model_lin.fit(reml=True)

# Exponential relaxation model y ~ beta_0 * x * exp(-lambda * age) (ML)
model_exp = FamilyLikelihood(Z, y, x, age, groups, cohort, linear=False)
fit_exp = model_exp.fit(reml=False, multistart=True)
print("Estimated half-life (years):", fit_exp["half_life"])
```

---

## 8. Function Reference Summary

| Function / Class | Module | Description |
| :--- | :--- | :--- |
| `Piece`, `make_piece`, `family_split` | `evg.core` | FWL covariate residualization and family-disjoint sample splitting. |
| `FactorMetric`, `pooled_sigma` | `evg.core` | Woodbury low-rank factor + diagonal covariance metric. |
| `crossfit_engine`, `total_information` | `evg.core` | Chunked cross-fitting U-statistic engine and total quadratic energy. |
| `clock_visibility`, `stratified_enrichment` | `evg.core` | Linear clock projection and bin-matched annotation enrichment. |
| `crossfit_alignment`, `memory_projection` | `evg.core` | Directional cosine alignment and longitudinal memory retention ratio. |
| `subspace_equivalence` | `evg.core` | Wald-ellipsoid simultaneous multi-clock equivalence bound (with exact Moré–Sorensen boundary solver). |
| `dl_and_reml_mhksj_1d` | `evg.core` | 1D DerSimonian–Laird and REML + modified HKSJ meta-analysis. |
| `ClockPortfolioMetric`, `clock_score_visibility` | `evg.subspace` | Score-space multi-clock visibility and full-covariance LOCO inference. |
| `candidate_subspace_decomposition` | `evg.subspace` | Mahalanobis, Schur incremental, $d_{\mathrm{eff}}$-balanced, and diagonal block decomposition. |
| `predicted_reconstruction_bias` | `evg.reconstruction` | Closed-form missing-probe reconstruction slope bias and Schur innovation loss. |
| `FamilyLikelihood` | `evg.longitudinal` | Concentrated Gaussian family random-intercept longitudinal ML/REML solver. |
| `family_fold_assignments` | `evg.core` | Reusable family fold map for related exposure fields with different sample sets. |
| `read_methylomni_bundle` | `evg.io` | Load native scores, complete weights, masks and ID-aligned metadata from MethylOmni 0.4.1. |

See [Methods and assumptions](../docs/methods_and_assumptions.md) for reference independence, shared-family fold maps, ratio interpretation, and scoring-space distinctions.
