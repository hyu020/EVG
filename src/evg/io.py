"""Read the CSV bundle exported by MethylOmni::export_evg_inputs()."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np


def _records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _matrix(path, boolean=False):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    columns = rows[0][1:]
    ids = [r[0] for r in rows[1:]]
    if len(set(ids)) != len(ids) or len(set(columns)) != len(columns):
        raise ValueError(f"Duplicate matrix identifiers in {path.name}.")
    def value(s):
        if boolean:
            if s not in ("TRUE", "FALSE"):
                raise ValueError(f"Invalid logical value in {path.name}.")
            return s == "TRUE"
        return np.nan if s in ("NA", "NaN", "") else float(s)
    data = np.array([[value(s) for s in r[1:]] for r in rows[1:]], dtype=bool if boolean else float)
    if data.shape != (len(ids), len(columns)):
        raise ValueError(f"Invalid matrix dimensions in {path.name}.")
    return data, ids, columns


def read_methylomni_bundle(directory) -> dict:
    """Load scores, complete linear weights, masks and sample metadata.

    Identifier order is validated rather than inferred from dimensions. B and W
    are absent in a scores-only bundle. Scores are native outputs; W describes
    the linear predictor and must be interpreted with clock_metadata. In B,
    missing required probes remain NaN. Do not fit a reference covariance or
    exposure field to all-missing columns without a suitable reference strategy.
    """
    root = Path(directory)
    manifest = {r["key"]: r["value"] for r in _records(root / "bundle_metadata.csv")}
    if manifest.get("format_version") != "1" or manifest.get("matrix_orientation") != "sample_by_feature":
        raise ValueError("Unsupported EVG bundle format or matrix orientation.")
    scores, sample_ids, clock_ids = _matrix(root / "scores.csv")
    meta = _records(root / "sample_metadata.csv")
    if [r["sample_id"] for r in meta] != sample_ids:
        raise ValueError("Sample metadata order does not match score rows.")
    clock_meta = _records(root / "clock_metadata.csv")
    if [r["clock_id"] for r in clock_meta] != clock_ids:
        raise ValueError("Clock metadata order does not match score columns.")
    cov_names = [k for k in meta[0] if k.startswith("covariate_")]
    number = lambda s: np.nan if s in ("NA", "NaN", "") else float(s)
    out = dict(scores=scores, sample_ids=sample_ids, clock_ids=clock_ids,
               clock_metadata=clock_meta, mode=manifest["mode"], B=None, W=None,
               B_observed=None, W_observed=None, observed_probe_ids=[],
               observed_probe_mask=None,
               missing_mask=None, probe_ids=[], weight_clock_ids=[], intercepts={},
               platform_missing=None, covariate_names=[k[10:] for k in cov_names])
    out["exposure"] = np.array([number(r["exposure"]) for r in meta]) if "exposure" in meta[0] else None
    out["clusters"] = np.array([r["cluster_id"] for r in meta]) if "cluster_id" in meta[0] else None
    out["covariates"] = np.array([[number(r[k]) for k in cov_names] for r in meta]) if cov_names else None
    have_b, have_w = (root / "B.csv").exists(), (root / "W.csv").exists()
    if have_b != have_w or (manifest["mode"] == "scores" and have_b):
        raise ValueError("Inconsistent probe files for the bundle mode.")
    if have_b:
        B, ids, probes = _matrix(root / "B.csv")
        W, w_probes, w_clocks = _matrix(root / "W.csv")
        mask, mask_ids, mask_probes = _matrix(root / "missing_mask.csv", boolean=True)
        if ids != sample_ids or w_probes != probes or mask_ids != sample_ids or mask_probes != probes:
            raise ValueError("Probe matrix, weight or mask identifiers do not align.")
        if not set(w_clocks).issubset(clock_ids) or not np.isfinite(W).all() or not np.array_equal(mask, ~np.isfinite(B)):
            raise ValueError("Invalid weights or missing-probe mask.")
        probe_meta = _records(root / "probe_metadata.csv")
        if [r["probe_id"] for r in probe_meta] != probes:
            raise ValueError("Probe metadata does not match B columns.")
        intercepts = {r["clock_id"]: float(r["intercept"]) for r in _records(root / "intercepts.csv")}
        if set(intercepts) != set(w_clocks):
            raise ValueError("Intercepts do not match linear weight columns.")
        platform_missing = np.array([r["platform_missing"] == "TRUE" for r in probe_meta], dtype=bool)
        obs_mask = ~platform_missing
        out.update(B=B, W=W, probe_ids=probes, weight_clock_ids=w_clocks,
                   missing_mask=mask, intercepts=intercepts,
                   platform_missing=platform_missing,
                   observed_probe_mask=obs_mask,
                   observed_probe_ids=[p for p, keep in zip(probes, obs_mask) if keep],
                   B_observed=B[:, obs_mask],
                   W_observed=W[obs_mask, :])
    return out
