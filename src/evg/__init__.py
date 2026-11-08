"""
EVG: Exposure-Visibility Geometry for DNA Methylation & Epigenetic Clocks
=========================================================================

A statistical framework for cross-fitted quadratic exposure information,
epigenetic clock subspace visibility, missing-probe covariance-coherence
reconstruction bias, and longitudinal family mixed-effects kinetics.
"""

from .core import (
    Piece,
    make_piece,
    family_split,
    family_fold_assignments,
    pooled_sigma,
    FactorMetric,
    crossfit_engine,
    total_information,
    clock_visibility,
    stratified_enrichment,
    annotation_design,
    crossfit_alignment,
    memory_projection,
    subspace_equivalence,
    quantile_bins,
    dl_and_reml_mhksj_1d,
)
from .subspace import (
    ClockPortfolioMetric,
    clock_score_visibility,
    candidate_subspace_decomposition,
)
from .reconstruction import predicted_reconstruction_bias
from .longitudinal import FamilyLikelihood
from .io import read_methylomni_bundle

__version__ = "1.0.1"

__all__ = [
    "Piece",
    "make_piece",
    "family_split",
    "family_fold_assignments",
    "pooled_sigma",
    "FactorMetric",
    "ClockPortfolioMetric",
    "crossfit_engine",
    "total_information",
    "clock_visibility",
    "clock_score_visibility",
    "candidate_subspace_decomposition",
    "stratified_enrichment",
    "annotation_design",
    "crossfit_alignment",
    "memory_projection",
    "subspace_equivalence",
    "quantile_bins",
    "dl_and_reml_mhksj_1d",
    "predicted_reconstruction_bias",
    "FamilyLikelihood",
    "read_methylomni_bundle",
]
