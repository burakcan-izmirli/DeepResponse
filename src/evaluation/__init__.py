"""Evaluation packages for the DeepResponse pipeline."""

from src.evaluation.metrics import (
    compute_grouped_correlation,
    compute_metrics,
    evaluate_test_metrics,
)
from src.evaluation.prediction_diagnostics import compute_prediction_diagnostics


def visualize_results(*args, **kwargs):
    """Lazy visualization import so metric utilities work without matplotlib."""
    from src.evaluation.visualization import visualize_results as _visualize_results

    return _visualize_results(*args, **kwargs)

__all__ = [
    "compute_grouped_correlation",
    "compute_metrics",
    "compute_prediction_diagnostics",
    "evaluate_test_metrics",
    "visualize_results",
]
