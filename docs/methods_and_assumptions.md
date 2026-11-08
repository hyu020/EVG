# Methods and assumptions

EVG separates the exposure effect field, the part visible to a clock portfolio,
and the information lost when required probes are reconstructed. The algebraic
identities and the uncertainty calculations have different assumptions.

## Independent effect estimates and reference metrics

A cross-product of two independent, unbiased effect estimates removes their
additive self-noise term. With a fixed covariance metric and a common population
effect, its expectation is the squared metric norm of that effect. If effects
differ between cohorts, the estimand is a weighted cross-cohort inner product,
not a within-cohort squared norm. Opposite effects can cancel.

Fit CpG and clock portfolio metrics on independent reference data. A metric
fitted using the analysis outcomes is statistically dependent on the effects;
fixed-metric unbiasedness no longer follows. `clock_score_visibility` therefore
requires a supplied reference by default. `allow_in_sample_metric=True` is an
explicit exploratory option and returns `metric_source="analysis_cohorts"`.
The package cannot verify reference independence from an anonymous numeric array.

## Families, repeated measures and cross-products

`family_split` keeps related rows together. For related exposure fields, construct
one fold map on the union of family IDs, then reuse it at all time points:

```python
folds = family_fold_assignments(all_family_ids, n_splits=2, seed=42)
birth = family_split("Birth", B_birth, x_birth, Z_birth, family_birth,
                     fold_assignments=folds)
later = family_split("Later", B_later, x_later, Z_later, family_later,
                     fold_assignments=folds)
alignment = crossfit_alignment(birth, later, metric, n_draw=1000)
```

These names refer to the user's aligned arrays; see the synthetic quickstart for
a complete data-generating example. Reusing a seed alone is insufficient when
the sets of families differ. With `shared_clusters=True`, products whose pieces
share a family or sample ID are excluded. Shared resampling weights account for
dependence between estimates; they do not make overlapping point-estimate
products independent. `n_excluded_overlap_pairs` records the exclusion count.
Use globally unique IDs, such as `cohort:family`, for independent cohorts whose
local family numbers happen to coincide.

Score-space analysis assumes family-disjoint cohorts. Its family labels are
local to each cohort. Within cohorts, CR1 sandwich covariance uses family sums
of the exposure-residual regression scores and a finite-sample correction. This
full covariance enters PC1 and LOCO inference. Without cluster IDs, HC3 is used.
CR1 and mHKSJ are approximate uncertainty methods, particularly with few families
or cohorts. The package does not claim exact finite-sample coverage for them.

## Energy, held-out prediction and simultaneous bounds

The population norm in a reference-whitened score space bounds projections onto
unit-reference-variance clock combinations. A cross-fitted estimate of its square
can be negative. Its square root after clipping is a display summary, not an
exact bound on the population effect.

LOCO learns one direction in the other cohorts and evaluates it in the held-out
cohort. Its pooled confidence interval describes held-out projections. It is not
a simultaneous confidence bound over all clock combinations, and fold estimates
share training data. A uniform equivalence claim requires a justified joint
confidence region, such as the Wald ellipsoid implemented by
`subspace_equivalence`, with its covariance and asymptotic assumptions stated.
The ellipsoid optimizer solves the geometric maximization, not the coverage
problem. A nonsignificant association alone does not establish equivalence.
Singular or ill-conditioned slope covariances are rejected for this inference;
a pseudoinverse must not turn unsupported directions into zero-width intervals.
Restrict to a prespecified estimable subspace or validate a covariance estimator
appropriate to the study design. Other energy analyses can continue separately.

## Weak denominators

Signed energies and unnormalized inner products are retained. For a normalized
ratio, `point_ratio` records the finite algebraic ratio, when available. A
bootstrap interval and `identifiable=True` require at least 20 draws, at least
97.5% positive finite denominator draws, and a positive lower 2.5% denominator
quantile. This is a documented bootstrap screening rule, not an exact
identification theorem. When it fails, the reported ratio estimate and interval
are NaN; the raw energies and point ratio remain available for interpretation.
Permutation draws represent a null distribution and do not assess denominator
uncertainty. More draws can improve numerical resolution but cannot recover a
population direction from an uninformative effect field.

## Missing probes and score spaces

The reconstruction identity uses complete linear weights and an effect field in
the same scoring coordinates as the reference covariance. It is exact conditional
on those quantities. Estimated effects and reference parameters carry additional
uncertainty. Conditional missing-probe variance does not include reference
estimation error, domain shift or unmeasured confounding.

MethylOmni 0.4.1 exports all required linear-clock probes, including absent probes
as NaN columns, their original weights, per-sample masks, intercepts and output
transforms. `read_methylomni_bundle` checks identifiers when loading the CSVs.
`scores` contains native outputs, whereas `W` describes linear predictors.
Inverse age links, sample standardization and CABRP reconstruction prevent a
general identity between native scores and `B @ W + intercept`.

An all-missing probe has no estimable target exposure slope. Use an observed-probe
analysis, or a clearly specified reference-based reconstruction/validation design;
do not interpret a zero-filled effect as evidence of a zero biological effect.
The exported probe basis is the union of requested clock probes, not the whole
epigenome. A scores-only bundle supports nonlinear clocks without assigning them
linear CpG weights.

## Validation and interpretation

The tests cover analytic identities, boundary cases, family covariance and input
alignment. The Monte Carlo script assesses null bias, type-I error and weak-signal
coverage for its stated generative model. It is not evidence for every data
distribution. Example outputs describe synthetic data, not biomedical findings.
Classical FWL regression, Woodbury and Schur identities, quadratic cross-products,
Wald regions and random-effects meta-analysis are the mathematical foundations;
EVG combines them for exposure visibility and reconstruction analysis.
