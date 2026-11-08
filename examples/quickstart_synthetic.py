"""Quickstart demonstration of Exposure-Visibility Geometry (EVG) on synthetic data."""

from __future__ import annotations
import numpy as np

from evg import (
    ClockPortfolioMetric,
    FamilyLikelihood,
    FactorMetric,
    annotation_design,
    clock_score_visibility,
    clock_visibility,
    crossfit_engine,
    family_split,
    make_piece,
    pooled_sigma,
    predicted_reconstruction_bias,
    quantile_bins,
    stratified_enrichment,
    subspace_equivalence,
    total_information,
)


def main() -> None:
    print("EVG 1.0.1 -- Exposure-Visibility Geometry Quickstart")
    print("-" * 64)

    rng = np.random.default_rng(1024)
    n_samples = 600
    n_families = 300
    p_loci = 100
    q_cov = 2

    families = np.repeat([f"FAM_{i:03d}" for i in range(n_families)], 2)
    x_exposure = rng.normal(0.0, 1.0, size=n_samples)
    Z_cov = rng.normal(size=(n_samples, q_cov))

    # Independent reference cohort for fitting the covariance metric
    B_loadings = rng.normal(0.0, 0.35, size=(p_loci, 3))
    Y_ref = rng.normal(size=(400, 3)) @ B_loadings.T + rng.normal(0.0, 0.85, size=(400, p_loci))
    Z_ref = rng.normal(size=(400, q_cov))
    piece_ref = make_piece("RefPanel", Y_ref, rng.normal(size=400), Z_ref)

    # Target cohorts under null and enriched 8-probe focal signal + weak background
    E_target = rng.normal(size=(n_samples, 3)) @ B_loadings.T + rng.normal(0.0, 0.85, size=(n_samples, p_loci))
    beta_true = np.full(p_loci, 0.05)
    beta_true[:8] = 0.22
    Y_null = E_target
    Y_alt = E_target + np.outer(x_exposure, beta_true)

    # 1. Cross-fitted quadratic energy under the null vs. naive plug-in quadratic form
    splits_null = family_split("NullCohort", Y_null, x_exposure, Z_cov, families, n_splits=2, seed=42)
    sigma_null = piece_ref.Br.std(axis=0, ddof=1)
    metric_null = FactorMetric(sigma_null)
    cf_null = crossfit_engine(splits_null, metric_null, n_draw=200, mode="permutation", seed=42)
    tot_null = total_information(cf_null)
    piece_full_null = make_piece("NullFull", Y_null, x_exposure, Z_cov, clusters=families)
    naive_null_energy = float(np.sum((piece_full_null.delta() / sigma_null) ** 2))
    print("\n1. Cross-fitted quadratic information under null (beta = 0):")
    print(f"   Naive plug-in energy ||delta_hat||^2 : {naive_null_energy:+.5f}")
    print(f"   Cross-fitted energy V_total          : {tot_null['estimate']:+.5f} (P = {tot_null['p_perm_one_sided']:.3f})")

    # 2. Clock visibility identity on localized signal
    splits_alt = family_split("SignalCohort", Y_alt, x_exposure, Z_cov, families, n_splits=2, seed=42)
    sigma_alt = sigma_null
    metric_alt = FactorMetric(sigma_alt)
    w_clock = np.zeros((p_loci, 1))
    w_clock[:8, 0] = 1.0 / np.sqrt(8.0)

    cf_alt = crossfit_engine(splits_alt, metric_alt, n_draw=200, mode="bootstrap", W=w_clock, seed=42)
    vis = clock_visibility(cf_alt, metric_alt, w_clock, ridge=0.0)
    d0, d1 = splits_alt[0].delta(), splits_alt[1].delta()
    g_norm = float((w_clock[:, 0] * sigma_alt) @ (w_clock[:, 0] * sigma_alt))
    direct_prod = float(((w_clock[:, 0] @ d0) * (w_clock[:, 0] @ d1)) / g_norm)
    print("\n2. Single-clock visibility identity:")
    print(f"   V_S(w) from clock_visibility         : {vis['V_S']['estimate']:+.6f}")
    print(f"   Direct cross-split product           : {direct_prod:+.6f}")
    print(f"   Absolute difference                  : {abs(vis['V_S']['estimate'] - direct_prod):.2e}")

    # 3. Annotation energy enrichment
    annot_mask = np.zeros(p_loci, dtype=bool)
    annot_mask[:8] = True
    bins = quantile_bins(sigma_alt, q=2)
    ann_mat = annotation_design(annot_mask, bins)
    cf_ann = crossfit_engine(splits_alt, metric_alt, n_draw=200, mode="bootstrap", annotations=ann_mat, seed=42)
    enr = stratified_enrichment(cf_ann, annot_mask, bins)
    print("\n3. Annotation subspace concentration:")
    print(f"   Annotation energy                    : {enr['annotation_energy']['estimate']:+.5f}")
    print(f"   Share of total energy                : {100.0 * enr['share_of_total']['estimate']:.1f}%")
    print(f"   Per-probe fold enrichment            : {enr['enrichment']['estimate']:.2f}x")

    # 4. Missing-probe reconstruction bias using independent reference metric
    metric_ref = FactorMetric.fit(piece_ref.Br, rank=3, shrinkage=0.15)
    missing_mask = np.zeros(p_loci, dtype=bool)
    missing_mask[:6] = True
    piece_full_alt = make_piece("SignalFull", Y_alt, x_exposure, Z_cov, clusters=families)
    tr_bias = predicted_reconstruction_bias(
        w=w_clock[:, 0],
        delta=piece_full_alt.delta(),
        metric=metric_ref,
        missing=missing_mask,
    )
    print("\n4. Missing-probe conditional reconstruction bias:")
    print(f"   Coherent fraction                    : {tr_bias['coherent_fraction']:.4f}")
    print(f"   Full-probe slope                     : {tr_bias['true_slope']:+.5f}")
    print(f"   Closed-form slope bias (-w_M' r_M)   : {tr_bias['predicted_bias']:+.5f}")
    print(f"   Predicted reconstructed slope        : {tr_bias['predicted_slope']:+.5f}")
    print(f"   Cauchy-Schwarz upper bound           : {tr_bias['schur_cs_bias_bound']:+.5f}")

    # 5. Score-space clock portfolio visibility
    score_cohorts = [
        rng.normal(size=(160, 10)) for _ in range(4)
    ]
    exp_cohorts = [rng.normal(size=160) for _ in range(4)]
    ref_port = ClockPortfolioMetric.fit([rng.normal(size=(400, 10))], shrinkage=0.10)
    port_vis = clock_score_visibility(score_cohorts, exp_cohorts, metric=ref_port, n_boot=200, seed=42)
    print("\n5. Score-space multi-clock portfolio visibility (null benchmark):")
    print(f"   Cross-cohort V_S                     : {port_vis['V_S']:+.5f} (95% CI [{port_vis['V_S_ci_low']:+.4f}, {port_vis['V_S_ci_high']:+.4f}])")
    print(f"   Out-of-sample LOCO slope             : {port_vis['LOCO_meta']['estimate']:+.5f} (REML-mHKSJ P = {port_vis['LOCO_meta']['reml_mhksj_p']:.3f})")

    # 6. Longitudinal mixed-effects relaxation model
    n_fams_long = 60
    fam_ids_long = np.repeat([f"F_{i:02d}" for i in range(n_fams_long)], 3)
    ages = np.tile(np.array([0.0, 4.0, 8.0]), n_fams_long)
    ma_obs = np.repeat(rng.normal(0.0, 1.0, size=n_fams_long), 3)
    cohorts_long = np.repeat(["Cohort1", "Cohort2"], (n_fams_long * 3) // 2)
    u_fam = np.repeat(rng.normal(0.0, 0.04, size=n_fams_long), 3)
    y_long = 0.50 + 0.08 * ma_obs - 0.002 * ages - 0.006 * (ma_obs * ages) + u_fam + rng.normal(0.0, 0.03, size=len(ages))
    Z_long = np.column_stack([np.ones_like(ages), ages])

    model = FamilyLikelihood(Z_long, y_long, ma_obs, ages, fam_ids_long, cohorts_long, linear=True)
    fit = model.fit(reml=True)
    b_ma = float(fit["coefficients"][-2])
    se_ma = float(np.sqrt(fit["vcov"][-2, -2]))
    b_int = float(fit["coefficients"][-1])
    se_int = float(np.sqrt(fit["vcov"][-1, -1]))
    print("\n6. Longitudinal family mixed-effects model (REML):")
    print(f"   Baseline exposure effect (true +0.080): {b_ma:+.4f} (SE = {se_ma:.4f})")
    print(f"   Exposure x age slope     (true -0.006): {b_int:+.4f} (SE = {se_int:.4f})")
    print("-" * 64)


if __name__ == "__main__":
    main()
