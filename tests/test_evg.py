"""Unit tests for the EVG package (compatible with both unittest and pytest)."""

from __future__ import annotations

import unittest
import numpy as np
from scipy import stats

from evg import (
    ClockPortfolioMetric,
    FamilyLikelihood,
    FactorMetric,
    annotation_design,
    candidate_subspace_decomposition,
    clock_score_visibility,
    clock_visibility,
    crossfit_alignment,
    crossfit_engine,
    dl_and_reml_mhksj_1d,
    family_split,
    make_piece,
    memory_projection,
    pooled_sigma,
    predicted_reconstruction_bias,
    quantile_bins,
    stratified_enrichment,
    subspace_equivalence,
    total_information,
)
from evg.core import _ellipsoid_max_norm


def _synthetic_cohort(seed: int = 123):
    rng = np.random.default_rng(seed)
    n = 240
    n_fam = 120
    p = 40
    families = np.repeat(np.arange(n_fam), 2)
    x = rng.normal(size=n)
    Z = rng.normal(size=(n, 2))
    beta_true = np.zeros(p)
    beta_true[:5] = 0.22
    Y = np.outer(x, beta_true) + rng.normal(scale=0.8, size=(n, p))
    return Y, x, Z, families, beta_true


class TestEVGPackage(unittest.TestCase):
    def test_exact_clock_visibility_identity(self):
        Y, x, Z, families, _ = _synthetic_cohort(seed=101)
        splits = family_split("CohortA", Y, x, Z, families, n_splits=2, seed=101)
        sigma = pooled_sigma(splits)
        metric = FactorMetric(sigma)

        rng = np.random.default_rng(999)
        for _ in range(5):
            w = rng.normal(size=(Y.shape[1], 1))
            cf = crossfit_engine(splits, metric, n_draw=10, mode="bootstrap", W=w, seed=101)
            vis = clock_visibility(cf, metric, w, ridge=0.0)
            d0 = splits[0].delta()
            d1 = splits[1].delta()
            g_norm = float((w[:, 0] * sigma) @ (w[:, 0] * sigma))
            expected = float(((w[:, 0] @ d0) * (w[:, 0] @ d1)) / g_norm)
            self.assertTrue(np.isclose(vis["V_S"]["estimate"], expected, atol=1e-12))

    def test_null_unbiasedness_and_family_cluster_propagation(self):
        rng = np.random.default_rng(2026)
        n = 300
        p = 50
        families = np.array([f"FAM_{i // 2:03d}" for i in range(n)])
        x = rng.normal(size=n)
        Z = rng.normal(size=(n, 2))
        Y_null = rng.normal(size=(n, p))

        splits = family_split("NullCohort", Y_null, x, Z, families, n_splits=2, seed=2026)
        self.assertIsNotNone(splits[0].clusters)
        self.assertIsNotNone(splits[1].clusters)
        self.assertEqual(len(set(splits[0].clusters).intersection(set(splits[1].clusters))), 0)

        sigma = pooled_sigma(splits)
        metric = FactorMetric(sigma)
        cf = crossfit_engine(splits, metric, n_draw=50, mode="permutation", seed=2026)
        tot = total_information(cf)

        piece_full = make_piece("NullFull", Y_null, x, Z, clusters=families)
        naive_energy = float(np.sum((piece_full.delta() / sigma) ** 2))
        self.assertGreater(naive_energy, 0.05)
        self.assertLess(abs(tot["estimate"]), naive_energy)

    def test_missing_covariate_row_filtering(self):
        Y, x, Z, families, _ = _synthetic_cohort(seed=202)
        Z_missing = Z.copy()
        Z_missing[0, 0] = np.nan
        Z_missing[3, 1] = np.nan
        piece = make_piece("MissingCovCohort", Y, x, Z_missing, clusters=families)
        self.assertEqual(piece.n, len(x) - 2)
        self.assertEqual(piece.meta["n_dropped_rows"], 2)
        self.assertEqual(piece.meta["kept_covariate_cols"], [0, 1])
        self.assertEqual(len(piece.clusters), len(x) - 2)

    def test_ellipsoid_max_norm_boundary_and_hard_cases(self):
        # 1. Zero-effect boundary case: 4 cohorts with V_m = 0.001 * I_3 => V_pool = 0.00025 * I_3
        theta_list = [np.zeros(3) for _ in range(4)]
        cov_list = [np.eye(3) * 0.001 for _ in range(4)]
        eq = subspace_equivalence(theta_list, cov_list, np.eye(3), dims=(1, 2, 3), random_effects=False)
        expected_3d = float(np.sqrt(stats.chi2.ppf(0.95, 3) * 0.001 / 4.0))
        self.assertTrue(np.isclose(eq["bounds"][3], expected_3d, atol=1e-10))

        # 2. Non-zero mean orthogonal to top eigenspace (Moré-Sorensen hard case)
        a = np.array([0.0, 0.01])
        V = np.diag([0.01, 0.0001])
        bound = _ellipsoid_max_norm(a, V, 0.95)
        c = stats.chi2.ppf(0.95, 2)
        w2_star = np.sqrt(0.0001) * 0.01 / (0.01 - 0.0001)
        w1_star = np.sqrt(c - w2_star ** 2)
        feas_pt = np.array([np.sqrt(0.01) * w1_star, 0.01 + np.sqrt(0.0001) * w2_star])
        self.assertTrue(np.isclose(bound, float(np.linalg.norm(feas_pt)), atol=1e-10))
        self.assertGreater(bound, 0.2449)

    def test_weak_denominator_handling_in_alignment_and_memory(self):
        rng = np.random.default_rng(0)
        n = 120
        p = 30
        fams = np.repeat(np.arange(60), 2)
        splits_a = family_split("NullA", rng.normal(size=(n, p)), rng.normal(size=n), None, fams, seed=1)
        splits_b = family_split("NullB", rng.normal(size=(n, p)), rng.normal(size=n), None,
                                np.array([f"B_{f}" for f in fams]), seed=2)
        metric = FactorMetric(np.ones(p))
        res = memory_projection(splits_a, splits_b, metric, n_draw=20, seed=0)
        # Raw inner products must remain finite signed numbers
        self.assertTrue(np.isfinite(res["V_aa"]["estimate"]))
        self.assertTrue(np.isfinite(res["V_bb"]["estimate"]))
        self.assertTrue(np.isfinite(res["V_ab"]["estimate"]))
        # If either V_aa or V_bb is non-positive, cosine must be NaN with identifiable=False, never 1e14
        if res["V_aa"]["estimate"] <= 0 or res["V_bb"]["estimate"] <= 0:
            self.assertFalse(res["cosine"]["identifiable"])
            self.assertTrue(np.isnan(res["cosine"]["estimate"]))
        else:
            if res["cosine"]["identifiable"]:
                self.assertTrue(np.isfinite(res["cosine"]["estimate"]))

    def test_reconstruction_coherence_and_bias_bounds(self):
        Y, x, Z, families, beta_true = _synthetic_cohort(seed=303)
        splits = family_split("RecCohort", Y, x, Z, families, n_splits=2, seed=303)
        sigma = pooled_sigma(splits)
        metric = FactorMetric.fit(splits[1].Br, rank=3, shrinkage=0.15, sigma=sigma)

        w = np.zeros(Y.shape[1])
        w[:5] = 0.2
        missing = np.zeros(Y.shape[1], dtype=bool)
        missing[:3] = True

        res = predicted_reconstruction_bias(w, beta_true, metric, missing)
        self.assertGreaterEqual(res["info_retained_fraction"], 0.0)
        self.assertLessEqual(res["info_retained_fraction"], 1.0 + 1e-9)
        self.assertLessEqual(abs(res["predicted_bias"]), res["schur_cs_bias_bound"] + 1e-6)

    def test_score_space_visibility_and_candidate_decomposition(self):
        rng = np.random.default_rng(707)
        scores_list, exp_list, cov_list, cl_list, references = [], [], [], [], []
        for m in range(4):
            n = 120
            x = rng.normal(size=n)
            z = rng.normal(size=(n, 2))
            cl = np.repeat(np.arange(60), 2)
            latent = rng.normal(size=(n, 3))
            loadings = rng.normal(size=(3, 8))
            references.append(rng.normal(size=(200, 3)) @ loadings + rng.normal(scale=0.5, size=(200, 8)))
            S = np.outer(x, np.array([0.25, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])) + latent @ loadings + rng.normal(scale=0.5, size=(n, 8))
            scores_list.append(S)
            exp_list.append(x)
            cov_list.append(z)
            cl_list.append(cl)

        ref_metric = ClockPortfolioMetric.fit(references, shrinkage=0.10)
        vis = clock_score_visibility(scores_list, exp_list, cov_list, cl_list, metric=ref_metric, n_boot=100, seed=707)
        self.assertGreater(vis["V_S"], 0.01)
        self.assertGreater(vis["LOCO_meta"]["estimate"], 0.05)

        P = 12
        C_ref = np.eye(P)
        C_ref[:4, :4] = 0.7
        np.fill_diagonal(C_ref, 1.0)
        slopes = [np.r_[np.full(4, 0.18), np.zeros(8)] + rng.normal(scale=0.02, size=P) for _ in range(4)]
        weights = [100.0, 120.0, 90.0, 110.0]
        block_mask = np.zeros(P, dtype=bool)
        block_mask[:4] = True
        dec = candidate_subspace_decomposition(slopes, weights, C_ref, block_mask=block_mask)
        self.assertGreater(dec["mahalanobis_total"]["estimate"], 0.01)
        self.assertGreater(dec["deff_balanced_block"]["share_of_total"], 0.5)

    def test_dl_reml_and_family_likelihood_with_string_ids(self):
        y = np.array([0.10, 0.12, 0.09, 0.11, 0.13])
        s2 = np.array([0.001, 0.0012, 0.0009, 0.0011, 0.0015])
        meta = dl_and_reml_mhksj_1d(y, s2)
        self.assertTrue(np.isclose(meta["reml_estimate"], 0.11, atol=0.02))
        self.assertGreater(meta["reml_mhksj_se"], 0.0)

        rng = np.random.default_rng(505)
        fams = np.repeat([f"FAM_{i:02d}" for i in range(30)], 3)
        ages = np.tile([0.0, 5.0, 10.0], 30)
        ma = np.repeat(rng.normal(size=30), 3)
        cohorts = np.repeat(["Cohort_A", "Cohort_B"], 45)
        Z_cov = np.column_stack([np.ones_like(ages), ages])
        y_long = 1.0 + 0.15 * ma - 0.01 * (ma * ages) + rng.normal(scale=0.04, size=len(ages))

        fl = FamilyLikelihood(Z_cov, y_long, ma, ages, fams, cohorts, linear=True)
        fit = fl.fit(reml=True)
        self.assertTrue(np.isclose(fit["coefficients"][-2], 0.15, atol=0.05))
        self.assertTrue(np.isclose(fit["coefficients"][-1], -0.01, atol=0.005))


if __name__ == "__main__":
    unittest.main()
