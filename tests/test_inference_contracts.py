"""Regression tests for independent folds and family-robust inference."""
import unittest
import numpy as np
from evg import FactorMetric, ClockPortfolioMetric, family_split, family_fold_assignments, crossfit_alignment, clock_score_visibility, make_piece, crossfit_engine, subspace_equivalence
from evg.core import _ratio_summary


class TestInferenceContracts(unittest.TestCase):
    def test_unobserved_probe_is_not_encoded_as_zero_effect(self):
        rng = np.random.default_rng(17)
        B = rng.normal(size=(30, 3)); x = rng.normal(size=30)
        B[:, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "unobserved probe"):
            make_piece("AbsentProbe", B, x)
        piece_obs = make_piece("AbsentProbeDropped", B, x, drop_unobserved_probes=True)
        self.assertEqual(piece_obs.p, 2)
        self.assertEqual(piece_obs.meta["n_dropped_unobserved_probes"], 1)
        B[:, 2] = rng.normal(size=30)
        B[0, 1] = np.nan
        piece = make_piece("PartialMissing", B, x)
        self.assertEqual(piece.meta["n_imputed_methylation_values"], 1)
        self.assertTrue(np.isnan(B[0, 1]))
        self.assertTrue(np.isfinite(piece.Br).all())

    def test_singular_covariance_cannot_produce_false_equivalence_bound(self):
        theta = [np.zeros(3)] * 3
        covariance = [np.diag([.001, .001, 0.])] * 3
        with self.assertRaisesRegex(ValueError, "estimable subspace"):
            subspace_equivalence(theta, covariance, np.eye(3))
        with self.assertRaisesRegex(ValueError, "nonzero rank"):
            subspace_equivalence(theta, [np.eye(3)] * 3, np.zeros((3, 3)))

    def test_sample_overlap_is_excluded_without_shared_family_mode(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=60); Y = rng.normal(size=(60, 4))
        ids = np.array([f"S{k}" for k in range(60)])
        a = make_piece("A", Y, x, sample_ids=ids)
        b = make_piece("B", Y, x, sample_ids=ids)
        with self.assertRaisesRegex(ValueError, "No independent pairs"):
            crossfit_engine([a, b], FactorMetric(np.ones(4)), n_draw=0)

    def test_union_family_folds_survive_missing_followup(self):
        rng = np.random.default_rng(4)
        family = np.repeat(np.arange(120), 2)
        mapping = family_fold_assignments(family, seed=7)
        Y = rng.normal(size=(240, 5)); x = rng.normal(size=240)
        a = family_split("Birth", Y, x, None, family, fold_assignments=mapping)
        keep = family % 3 != 0
        b = family_split("Followup", Y[keep], x[keep], None, family[keep], fold_assignments=mapping)
        for k in range(2):
            self.assertTrue(set(b[k].clusters).issubset(a[k].clusters))
        out = crossfit_alignment(a, b, FactorMetric(np.ones(5)), n_draw=0)
        self.assertEqual(out["n_pairs"]["ab"], 2)

    def test_shared_families_exclude_self_products(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=240)
        Y = rng.normal(size=(240, 20))
        families = np.repeat(np.arange(120), 2)
        a = family_split("A", Y, x, None, families, seed=7)
        b = family_split("B", Y, x, None, families, seed=7)
        result = crossfit_alignment(a, b, FactorMetric(np.ones(20)), n_draw=0)
        self.assertEqual(result["n_pairs"]["ab"], 2)
        self.assertEqual(result["n_excluded_overlap_pairs"], 2)
        self.assertAlmostEqual(result["V_ab"]["estimate"], result["V_aa"]["estimate"], places=12)
        self.assertAlmostEqual(result["V_bb"]["estimate"], result["V_aa"]["estimate"], places=12)

    def test_overlapping_folds_require_common_partition(self):
        rng = np.random.default_rng(42)
        Y = rng.normal(size=(240, 5)); x = rng.normal(size=240)
        families = np.repeat(np.arange(120), 2)
        a = family_split("A", Y, x, None, families, seed=1)
        b = family_split("B", Y, x, None, families, seed=2)
        with self.assertRaisesRegex(ValueError, "independent pairs"):
            crossfit_alignment(a, b, FactorMetric(np.ones(5)), n_draw=0)

    def test_weak_positive_denominator_is_not_identified(self):
        num = np.ones(101)
        den = np.r_[0.01, np.linspace(-0.1, 0.2, 100)]
        result = _ratio_summary(num, den, "bootstrap")
        self.assertFalse(result["identifiable"])
        self.assertTrue(np.isnan(result["estimate"]))
        self.assertEqual(result["point_ratio"], 100)
        strong = _ratio_summary(num, np.r_[2., np.linspace(1., 3., 100)], "bootstrap")
        self.assertTrue(strong["identifiable"])
        self.assertEqual(strong["estimate"], 0.5)
        perm_res = _ratio_summary(num, np.ones(101), "permutation")
        self.assertFalse(perm_res["identifiable"])
        self.assertEqual(perm_res["estimate"], 1.0)
        self.assertTrue(np.isnan(perm_res["ci_low"]))

    def test_cluster_covariance_matches_sandwich(self):
        rng = np.random.default_rng(11)
        C, xs, ids = [], [], []
        for _ in range(4):
            x = rng.normal(size=30)
            y = 0.25 * x[:, None] + rng.normal(size=(30, 2))
            C.append(np.repeat(y, 4, axis=0)); xs.append(np.repeat(x, 4))
            ids.append(np.repeat(np.arange(30), 4))
        metric = ClockPortfolioMetric.fit([rng.normal(size=(400, 2))])
        result = clock_score_visibility(C, xs, cohort_clusters=ids, metric=metric, n_boot=30)
        raw = C[0] / metric.scale
        xr = xs[0] - np.mean(xs[0]); Cr = raw - raw.mean(axis=0)
        ssx = xr @ xr
        residual = Cr - np.outer(xr, Cr.T @ xr / ssx)
        g = (xr[:, None] * residual).reshape(30, 4, 2).sum(axis=1)
        correction = 30 / 29 * 119 / 118
        expected = metric.whitening.T @ (correction * g.T @ g / ssx**2) @ metric.whitening
        np.testing.assert_allclose(result["within_cohort_covariances"][0], expected, atol=1e-12)
        independent = clock_score_visibility(C, xs, metric=metric, n_boot=30)
        self.assertGreater(np.trace(expected), 3 * np.trace(independent["within_cohort_covariances"][0]))

    def test_metric_and_input_list_contracts(self):
        rng = np.random.default_rng(5)
        C = [rng.normal(size=(60, 3)) for _ in range(3)]
        x = [rng.normal(size=60) for _ in C]
        with self.assertRaisesRegex(ValueError, "independent reference"):
            clock_score_visibility(C, x)
        with self.assertWarnsRegex(UserWarning, "not guaranteed"):
            out = clock_score_visibility(C, x, allow_in_sample_metric=True, n_boot=0)
        self.assertEqual(out["metric_source"], "analysis_cohorts")
        metric = ClockPortfolioMetric.fit([rng.normal(size=(100, 3))])
        with self.assertRaisesRegex(ValueError, "number of cohorts"):
            clock_score_visibility(C, x, cohort_clusters=[None], metric=metric)


if __name__ == "__main__":
    unittest.main()
