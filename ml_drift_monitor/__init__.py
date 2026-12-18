"""ml-drift-detection-monitor: reference-vs-current drift checks, stdlib only."""

from .monitor import DriftReport, FeatureDrift, Thresholds, compare_datasets
from .report import to_json, to_markdown
from .stats import (
    CategoryShare,
    category_breakdown,
    chi_square_p_value,
    cramers_v,
    total_variation_distance,
)

__all__ = [
    "CategoryShare",
    "DriftReport",
    "FeatureDrift",
    "Thresholds",
    "category_breakdown",
    "chi_square_p_value",
    "compare_datasets",
    "cramers_v",
    "to_json",
    "to_markdown",
    "total_variation_distance",
]

__version__ = "0.1.0"
