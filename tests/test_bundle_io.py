"""CSV round-trip contracts for MethylOmni export format 1."""
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
from evg import read_methylomni_bundle


class TestBundleReader(unittest.TestCase):
    def fixture(self, root):
        def write(name, rows):
            with (root / name).open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(rows)
        write("bundle_metadata.csv", [["key", "value"], ["format_version", "1"], ["mode", "both"], ["matrix_orientation", "sample_by_feature"]])
        write("sample_metadata.csv", [["sample_id", "exposure", "cluster_id", "covariate_age"], ["S1", 10, "F1", 1], ["S2", 20, "F1", 2]])
        write("clock_metadata.csv", [["clock_id", "output_transform", "score_space"], ["Linear", "identity", "native_output"], ["Nonlinear", "nonlinear", "native_output"]])
        write("scores.csv", [["", "Linear", "Nonlinear"], ["S1", 3, 9], ["S2", 4, 16]])
        write("B.csv", [["", "cg1", "cg2"], ["S1", .1, "NA"], ["S2", .2, "NA"]])
        write("W.csv", [["", "Linear"], ["cg1", 1], ["cg2", 2]])
        write("missing_mask.csv", [["", "cg1", "cg2"], ["S1", "FALSE", "TRUE"], ["S2", "FALSE", "TRUE"]])
        write("probe_metadata.csv", [["probe_id", "platform_missing"], ["cg1", "FALSE"], ["cg2", "TRUE"]])
        write("intercepts.csv", [["clock_id", "intercept"], ["Linear", 5]])
        return write

    def test_complete_weight_basis_and_native_scores_are_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.fixture(root)
            b = read_methylomni_bundle(root)
            np.testing.assert_array_equal(b["exposure"], [10., 20.])
            np.testing.assert_array_equal(b["covariates"], [[1.], [2.]])
            np.testing.assert_array_equal(b["platform_missing"], [False, True])
            self.assertTrue(np.isnan(b["B"][:, 1]).all())
            self.assertEqual(b["W"][1, 0], 2)
            self.assertEqual(b["weight_clock_ids"], ["Linear"])
            self.assertEqual(b["clock_ids"], ["Linear", "Nonlinear"])
            self.assertEqual(b["intercepts"]["Linear"], 5)
            self.assertEqual(b["observed_probe_ids"], ["cg1"])
            self.assertEqual(b["B_observed"].shape, (2, 1))
            self.assertEqual(b["W_observed"].shape, (1, 1))

    def test_permuted_metadata_and_corrupt_mask_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); write = self.fixture(root)
            write("sample_metadata.csv", [["sample_id"], ["S2"], ["S1"]])
            with self.assertRaisesRegex(ValueError, "metadata order"):
                read_methylomni_bundle(root)
            self.fixture(root)
            write("missing_mask.csv", [["", "cg1", "cg2"], ["S1", "FALSE", "FALSE"], ["S2", "FALSE", "TRUE"]])
            with self.assertRaisesRegex(ValueError, "missing-probe mask"):
                read_methylomni_bundle(root)


if __name__ == "__main__":
    unittest.main()
