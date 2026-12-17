"""ml-drift-detection-monitor: reference-vs-current drift checks, stdlib only."""

from .monitor import DriftReport, FeatureDrift, Thresholds, compare_datasets
from .report import to_json, to_markdown

__all__ = [
    "DriftReport",
    "FeatureDrift",
    "Thresholds",
    "compare_datasets",
    "to_json",
    "to_markdown",
]

__version__ = "0.1.0"
