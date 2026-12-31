"""DonorSupport: local effective donor support and donor-stratified calibration for single-cell reference mapping."""

from donorsupport.anndata_io import audit_reference_support
from donorsupport.audit import (
    compute_donor_support,
    summarize_monopolies,
)
from donorsupport.calibration import (
    CellLevelCalibrator,
    LODODonorCalibrator,
    MondrianLODODonorCalibrator,
    SplitDonorCalibrator,
    TwoAxisNoveltyAuditor,
    conformal_upper_quantile,
    evaluate_matched_coverage,
    weighted_upper_quantile,
)
from donorsupport.detectors import (
    CosineKNNDetector,
    DiagonalMahalanobisDetector,
    EuclideanKNNDetector,
    compute_mapping_confidence_axes,
    compute_vote_confidence,
    make_detector,
)
from donorsupport.embeddings import (
    HarmonyJointEmbedder,
    SymphonyLODOEmbedder,
    UnintegratedPCAEmbedder,
    optimal_cpu_workers,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "audit_reference_support",
    "compute_donor_support",
    "summarize_monopolies",
    "CellLevelCalibrator",
    "LODODonorCalibrator",
    "MondrianLODODonorCalibrator",
    "SplitDonorCalibrator",
    "TwoAxisNoveltyAuditor",
    "conformal_upper_quantile",
    "weighted_upper_quantile",
    "evaluate_matched_coverage",
    "EuclideanKNNDetector",
    "CosineKNNDetector",
    "DiagonalMahalanobisDetector",
    "compute_vote_confidence",
    "compute_mapping_confidence_axes",
    "make_detector",
    "UnintegratedPCAEmbedder",
    "SymphonyLODOEmbedder",
    "HarmonyJointEmbedder",
    "optimal_cpu_workers",
]
