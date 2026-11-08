# Methods and Statistical Assumptions

`EVG` separates the genome-wide or candidate exposure effect field, its projection onto a composite clock portfolio, and the slope bias introduced when missing probes are reconstructed under a reference covariance metric. This document summarizes the statistical conditions underlying each estimator.

## 1. Independent Effect Estimates and Reference Metrics

A cross-product of two statistically independent, unbiased slope estimates removes the positive self-noise bias $\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\boldsymbol{\Omega}_n)$. Under a fixed covariance metric $\boldsymbol{\Sigma}$ and a common population effect $\boldsymbol{\delta}$, the cross-fitted U-statistic has expectation $\boldsymbol{\delta}^\top \boldsymbol{\Sigma}^{-1} \boldsymbol{\delta}$. When population effects differ across cohorts, the estimand is the precision-weighted cross-cohort inner product $\boldsymbol{\delta}_A^\top \boldsymbol{\Sigma}^{-1} \boldsymbol{\delta}_B$.

Both probe-space (`FactorMetric`) and score-space (`ClockPortfolioMetric`) metrics should be fitted on an independent reference panel or out-of-fold split. Accordingly, `clock_score_visibility()` requires an external `metric` or `reference_scores` by default; setting `allow_in_sample_metric=True` is provided as an explicit exploratory option and records `metric_source="analysis_cohorts"`.

## 2. Family Clustering and Longitudinal Cross-Products

`family_split()` assigns all members of a family cluster to the same cross-fitting fold so that relatives never straddle training and evaluation splits. When comparing two exposure fields measured on overlapping families across developmental time points (such as birth and childhood follow-up where follow-up sample sets may be incomplete), construct a unified family fold map on the union of family identifiers and pass it to both calls:

```python
from evg import family_fold_assignments, family_split, crossfit_alignment

folds = family_fold_assignments(all_family_ids, n_splits=2, seed=42)
birth = family_split("Birth", B_birth, x_birth, Z_birth, family_birth, fold_assignments=folds)
later = family_split("Later", B_later, x_later, Z_later, family_later, fold_assignments=folds)
alignment = crossfit_alignment(birth, later, metric, n_draw=1000)
```

When `shared_clusters=True` (used by `crossfit_alignment()` and `memory_projection()`), `crossfit_engine()` automatically excludes split pairs $(i, k)$ that share any family or sample identifier (`n_excluded_overlap_pairs`), while aligning cluster-level bootstrap or permutation weights across the shared family IDs. For independent cohorts whose local family labels happen to use small integers (`1, 2, ...`), prefix the labels by cohort (e.g. `"CohortA:1"`) so distinct families are not conflated.

In score-space analyses (`clock_score_visibility()`), within-cohort slope covariance matrices are estimated using the finite-sample corrected **CR1** cluster-robust sandwich estimator when `cohort_clusters` are supplied, and **HC3** heteroskedasticity-consistent covariance when samples are independent. This full $K \times K$ covariance matrix propagates into both the whitened principal component (`PC1_meta`) and leave-one-cohort-out (`LOCO_meta`) standard errors.

## 3. Portfolio Energy, Held-Out Projections, and Simultaneous Bounds

By the Cauchy–Schwarz inequality, the whitened portfolio norm $\sqrt{V_S(\gamma)} = \|\mathbf{G}_{\text{reg}}^{-1/2}\boldsymbol{\delta}_C\|_2$ upper-bounds the exposure slope of every linear clock combination with unit regularized reference variance ($\mathbf{c}^\top \mathbf{G}_{\text{reg}}\mathbf{c} = 1$). Because the cross-fitted estimator $\hat{V}_S(\gamma)$ is unbiased for $V_S(\gamma)$, its point estimate can take slightly negative values under the null hypothesis.

* **Held-out projection (`LOCO_meta`):** Learns a single optimal clock combination $\hat{\mathbf{u}}_{-m}$ in the training cohorts and evaluates its out-of-sample slope $\hat{\mathbf{u}}_{-m}^\top \hat{\boldsymbol{\eta}}_m$ in cohort $m$, pooling across cohorts via DerSimonian–Laird and REML–mHKSJ.
* **Simultaneous subspace equivalence (`subspace_equivalence`):** Evaluates the exact maximum Euclidean norm over the $100(1-\alpha)\%$ joint Wald confidence ellipsoid via the secular boundary equation (Moré–Sorensen trust-region solver), providing a simultaneous upper bound across all unit-norm directions in the $d$-dimensional clock subspace. To prevent rank-deficient covariance matrices from collapsing confidence widths along unsupported directions, `subspace_equivalence()` requires a full-rank, well-conditioned pooled slope covariance on the target subspace.

## 4. Ratio and Cosine Identifiability Under Weak Denominators

Unnormalized quadratic energies and inner products (`V_S`, `V_total`, `V_aa`, `V_bb`, `V_ab`, `annotation_energy`) are always reported on their signed, unclipped scale. For normalized ratios (`rho_S`, `cosine`, `gamma_t_point`, `enrichment`, `share_of_total`):

* `point_ratio` records the algebraic ratio whenever the point denominator is strictly positive (`> 1e-12`).
* Under bootstrap resampling (`mode="bootstrap"` with `n_draw >= 20`), `identifiable=True` and bootstrap confidence intervals (`ci_low`, `ci_high`) are reported when at least 97.5% of bootstrap denominator draws are positive and the lower 2.5% denominator quantile exceeds zero; when the denominator distribution crosses zero, `estimate`, `ci_low`, and `ci_high` are set to `NaN` (`reason="denominator_not_separated_from_zero"`).
* When bootstrap denominator draws are not requested (`mode="permutation"` or `n_draw < 20`), `estimate` reports the finite `point_ratio` while `ci_low` and `ci_high` remain `NaN` (`identifiable=False`, `reason="denominator_uncertainty_not_assessed"`).

## 5. Missing Probes and MethylOmni Bundle Coordinates

`MethylOmni::export_evg_inputs()` (v0.4.1+) exports sample-aligned native clock scores (`scores.csv`), sample metadata (`sample_metadata.csv`), and—when `mode` is `"both"` or `"linear"`—the union of required linear clock probes (`B.csv`), complete linear weights (`W.csv`), sample-by-probe missingness masks (`missing_mask.csv`), platform-missing indicators (`probe_metadata.csv`), and clock intercepts (`intercepts.csv`).

`read_methylomni_bundle()` validates all row and column identifiers upon import and provides:
* `B`, `W`, `probe_ids`, `platform_missing`: Complete linear-clock probe basis (where probes absent on the target array appear as all-`NaN` columns in `B`). Use `W` and `platform_missing` with an external full-probe reference metric in `predicted_reconstruction_bias()`.
* `B_observed`, `W_observed`, `observed_probe_ids`, `observed_probe_mask`: Observed-probe subset with all-`NaN` platform-missing columns removed, ready for direct input to `make_piece()` or `family_split()` (or pass `drop_unobserved_probes=True` to `make_piece()`).
* `scores` vs. `B @ W`: `scores` contains native clock predictions from `MethylOmni` (which may incorporate non-linear inverse links such as Horvath's piecewise log-linear transformation or CABRP missing-probe projection), whereas `W` represents linear predictor weights.
