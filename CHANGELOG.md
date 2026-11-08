# Changelog

## [1.0.0] - 2026-11-08

### Added
- Core cross-fitted quadratic information engine (`Piece`, `make_piece`, `family_split`, `FactorMetric`, `crossfit_engine`, `total_information`, `clock_visibility`).
- Score-space clock portfolio visibility (`ClockPortfolioMetric`, `clock_score_visibility`) with full within-cohort residual covariance leave-one-cohort-out (LOCO) inference and REML-mHKSJ pooling.
- Multi-metric candidate subspace energy decomposition (`candidate_subspace_decomposition`) supporting correlation-aware Mahalanobis, Schur-complement incremental block energy, effective-dimension ($d_{\mathrm{eff}}$) block-balanced, and diagonal metrics.
- Missing-probe covariance-coherence slope-bias and Schur conditional innovation loss decomposition (`predicted_reconstruction_bias`).
- Concentrated Gaussian family random-intercept longitudinal likelihood (`FamilyLikelihood`) supporting exponential relaxation and linear interaction models across arbitrary family and cohort identifiers.
- Exact Moré-Sorensen boundary/hard-case solver for Wald-ellipsoid maximum norm (`subspace_equivalence`).
- Bioconductor-style user guide (`vignettes/EVG.Rmd`, `docs/EVG_User_Guide.md`), interactive Jupyter tutorial (`notebooks/EVG_Workflow_Tutorial.ipynb`), Conda environment specification (`environment.yml`), and `Dockerfile`.
