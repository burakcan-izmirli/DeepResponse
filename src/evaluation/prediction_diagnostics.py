"""Prediction-collapse diagnostics for DeepResponse predictions."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import compute_metrics


def _valid_float_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Flatten inputs to float arrays and keep only rows where both values are finite."""
    y_true_array = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred_array = np.asarray(y_pred, dtype=float).reshape(-1)
    valid = np.isfinite(y_true_array) & np.isfinite(y_pred_array)
    return y_true_array[valid], y_pred_array[valid]


def _mean_baseline_rmse(y_true: np.ndarray) -> float:
    """Return the RMSE of predicting the sample mean for every row."""
    mean_pred = np.full_like(y_true, float(np.mean(y_true)))
    return float(np.sqrt(np.mean((y_true - mean_pred) ** 2)))


def compute_collapse_diagnostics(y_true, y_pred, rmse: float) -> dict[str, float | str]:
    """Compute the collapse fields from finite rows and their precomputed RMSE."""
    y_true_array, y_pred_array = _valid_float_arrays(y_true, y_pred)
    if y_true_array.size == 0:
        return {"collapse_flag": "empty"}

    y_std = float(np.std(y_true_array))
    pred_std = float(np.std(y_pred_array))
    std_ratio = pred_std / y_std if y_std > 0 else float("nan")
    rmse_gain = _mean_baseline_rmse(y_true_array) - float(rmse)

    if y_true_array.size >= 2 and y_std > 0:
        slope, intercept = np.polyfit(y_true_array, y_pred_array, deg=1)
        slope = float(slope)
        intercept = float(intercept)
    else:
        slope = float("nan")
        intercept = float("nan")

    collapse_flag = "ok"
    if (
        np.isfinite(std_ratio)
        and np.isfinite(slope)
        and std_ratio < 0.65
        and slope < 0.35
        and rmse_gain < 0.10
    ):
        collapse_flag = "mean_collapse_suspected"
    elif np.isfinite(std_ratio) and std_ratio < 0.75:
        collapse_flag = "underdispersed_predictions"

    return {
        "pred_std_ratio": float(std_ratio),
        "calibration_slope_pred_on_true": slope,
        "calibration_intercept": intercept,
        "rmse_gain_vs_mean_baseline": rmse_gain,
        "collapse_flag": collapse_flag,
    }


def compute_prediction_diagnostics(
    y_true,
    y_pred,
) -> dict[str, float | str | int]:
    """Compute calibration and mean-collapse diagnostics for one prediction set."""
    y_true_array, y_pred_array = _valid_float_arrays(y_true, y_pred)
    if y_true_array.size == 0:
        return {"n": 0, "collapse_flag": "empty"}

    metrics = compute_metrics(y_true_array, y_pred_array)
    collapse = compute_collapse_diagnostics(
        y_true_array, y_pred_array, rmse=float(metrics["rmse"])
    )

    return {
        "n": int(y_true_array.size),
        "rmse": float(metrics["rmse"]),
        "mae": float(metrics["mae"]),
        "r2": float(metrics["r2"]),
        "pcc": float(metrics["pcc"]),
        "scc": float(metrics["scc"]),
        "y_mean": float(np.mean(y_true_array)),
        "pred_mean": float(np.mean(y_pred_array)),
        "y_std": float(np.std(y_true_array)),
        "pred_std": float(np.std(y_pred_array)),
        "pred_std_ratio": collapse["pred_std_ratio"],
        "calibration_slope_pred_on_true": collapse["calibration_slope_pred_on_true"],
        "calibration_intercept": collapse["calibration_intercept"],
        "mean_baseline_rmse": _mean_baseline_rmse(y_true_array),
        "rmse_gain_vs_mean_baseline": collapse["rmse_gain_vs_mean_baseline"],
        "pred_min": float(np.min(y_pred_array)),
        "pred_max": float(np.max(y_pred_array)),
        "true_min": float(np.min(y_true_array)),
        "true_max": float(np.max(y_true_array)),
        "collapse_flag": collapse["collapse_flag"],
    }


__all__ = ["compute_collapse_diagnostics", "compute_prediction_diagnostics"]
