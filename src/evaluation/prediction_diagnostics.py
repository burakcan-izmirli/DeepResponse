"""Prediction-collapse diagnostics for saved DeepResponse outputs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics


DEFAULT_GROUP_COLUMNS = ("fold", "drug_identity", "cell_line_name")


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


def load_prediction_frames(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Load one or more sample prediction files or result directories."""
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            logging.warning("Prediction path does not exist, skipping: %s", path)
            continue
        if path.is_dir():
            files = sorted(path.glob("**/sample_predictions.csv"))
        else:
            files = [path]
        if not files:
            logging.warning("No sample_predictions.csv files found under: %s", path)
            continue
        for file_path in files:
            frame = pd.read_csv(file_path)
            if "fold" not in frame.columns:
                frame.insert(0, "fold", file_path.parent.name)
            frame["source_file"] = str(file_path)
            frames.append(frame)

    if not frames:
        raise FileNotFoundError("No sample_predictions.csv files found.")
    out = pd.concat(frames, ignore_index=True)
    required = {"y_true", "y_pred"}
    missing = sorted(required - set(out.columns))
    if missing:
        raise ValueError(f"Prediction files are missing required columns: {missing}")
    return out


def summarize_by_group(
    predictions: pd.DataFrame,
    group_col: str,
    min_count: int = 3,
) -> pd.DataFrame:
    """Compute diagnostics for each group in a prediction frame."""
    if group_col not in predictions.columns:
        return pd.DataFrame()

    rows: list[dict[str, float | str | int]] = []
    for group_value, group_df in predictions.groupby(group_col, dropna=False):
        if len(group_df) < min_count:
            continue
        row = compute_prediction_diagnostics(group_df["y_true"], group_df["y_pred"])
        row[group_col] = group_value
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    cols = [group_col] + [col for col in rows[0] if col != group_col]
    return pd.DataFrame(rows)[cols].sort_values(
        ["collapse_flag", "rmse"], ascending=[False, False]
    )


def summarize_predictions(
    predictions: pd.DataFrame,
    group_columns: Iterable[str] = DEFAULT_GROUP_COLUMNS,
) -> dict[str, pd.DataFrame | dict[str, float | str | int]]:
    """Build overall and grouped diagnostic summaries."""
    report: dict[str, pd.DataFrame | dict[str, float | str | int]] = {
        "overall": compute_prediction_diagnostics(
            predictions["y_true"],
            predictions["y_pred"],
        )
    }
    for group_col in group_columns:
        group_summary = summarize_by_group(predictions, group_col)
        if not group_summary.empty:
            report[f"by_{group_col}"] = group_summary
    return report


def baseline_control_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize baseline_* prediction columns in an artifact, if present."""
    baseline_cols = [col for col in predictions.columns if col.startswith("baseline_")]
    rows = []
    for col in baseline_cols:
        row = compute_prediction_diagnostics(predictions["y_true"], predictions[col])
        row["baseline"] = col
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    cols = ["baseline"] + [col for col in rows[0] if col != "baseline"]
    return pd.DataFrame(rows)[cols].sort_values("rmse")


def write_diagnostic_report(
    paths: Iterable[str | Path],
    output_dir: str | Path,
    group_columns: Iterable[str] = DEFAULT_GROUP_COLUMNS,
) -> dict[str, pd.DataFrame | dict[str, float | str | int]]:
    """Load predictions, summarize diagnostics, and write CSV/JSON artifacts."""
    predictions = load_prediction_frames(paths)
    report = summarize_predictions(predictions, group_columns=group_columns)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([report["overall"]]).to_csv(out / "overall_diagnostics.csv", index=False)
    for key, value in report.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(out / f"{key}.csv", index=False)

    baseline_summary = baseline_control_summary(predictions)
    if not baseline_summary.empty:
        baseline_summary.to_csv(out / "baseline_controls_summary.csv", index=False)

    return report


__all__ = [
    "baseline_control_summary",
    "compute_collapse_diagnostics",
    "compute_prediction_diagnostics",
    "load_prediction_frames",
    "summarize_by_group",
    "summarize_predictions",
    "write_diagnostic_report",
]
