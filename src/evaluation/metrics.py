"""Metric computation and evaluation reporting for model predictions."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from config.constants import BINARY_THRESHOLD

def compute_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    binary_threshold: float = BINARY_THRESHOLD,
) -> dict[str, float]:
    """Compute regression and binary classification metrics."""
    y_true = _convert_1d_numpy(y_true)
    y_pred = _convert_1d_numpy(y_pred)

    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"y_true and y_pred length mismatch: {y_true.shape[0]} != {y_pred.shape[0]}"
        )

    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not valid_mask.all():
        y_true = y_true[valid_mask]
        y_pred = y_pred[valid_mask]

    _nan = float("nan")
    n_samples = y_true.shape[0]
    if n_samples == 0:
        return dict.fromkeys(
            ("mse", "rmse", "mae", "r2", "pcc", "pcc_p", "scc", "scc_p",
             "accuracy", "precision", "recall", "f1", "mcc"),
            _nan,
        )

    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    if n_samples > 2 and np.std(y_true) > 0.0 and np.std(y_pred) > 0.0:
        pcc, pcc_p = pearsonr(y_true, y_pred)
        scc, scc_p = spearmanr(y_true, y_pred)
        pcc, pcc_p, scc, scc_p = float(pcc), float(pcc_p), float(scc), float(scc_p)
    else:
        pcc = pcc_p = scc = scc_p = _nan

    y_true_binary = (y_true >= binary_threshold).astype(int)
    y_pred_binary = (y_pred >= binary_threshold).astype(int)
    accuracy = float(accuracy_score(y_true_binary, y_pred_binary))
    precision = float(precision_score(y_true_binary, y_pred_binary, zero_division=0))
    recall = float(recall_score(y_true_binary, y_pred_binary, zero_division=0))
    f1 = float(f1_score(y_true_binary, y_pred_binary, zero_division=0))
    mcc = float(matthews_corrcoef(y_true_binary, y_pred_binary))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "pcc": pcc,
        "pcc_p": pcc_p,
        "scc": scc,
        "scc_p": scc_p,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
    }


_GROUPED_CORRELATION_GROUPS: tuple[tuple[str, str], ...] = (
    ("cell_line_name", "per_cell"),
    ("drug_identity", "per_drug"),
)


def compute_grouped_correlation(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    groups: ArrayLike,
    *,
    min_samples: int = 3,
) -> dict[str, float]:
    """Compute PCC/SCC within each group, then average across groups.

    Returns mean and median of the per-group correlations, plus how many
    groups contributed. Use this for drug-stratified evaluation: grouping on
    ``cell_line_name`` gives the rank-correlation across unseen drugs *within*
    each cell line, which the flat correlation across all (drug, cell) pairs
    conflates with cell-baseline alignment.
    """
    y_true_array = _convert_1d_numpy(y_true)
    y_pred_array = _convert_1d_numpy(y_pred)
    if isinstance(groups, (pd.DataFrame, pd.Series)):
        group_array = groups.to_numpy().reshape(-1)
    else:
        group_array = np.asarray(groups).reshape(-1)

    if not (y_true_array.shape[0] == y_pred_array.shape[0] == group_array.shape[0]):
        raise ValueError(
            "y_true, y_pred, and groups must have the same length; got "
            f"{y_true_array.shape[0]}, {y_pred_array.shape[0]}, {group_array.shape[0]}"
        )

    valid_mask = np.isfinite(y_true_array) & np.isfinite(y_pred_array)
    if not valid_mask.all():
        y_true_array = y_true_array[valid_mask]
        y_pred_array = y_pred_array[valid_mask]
        group_array = group_array[valid_mask]

    _nan = float("nan")
    summary = {
        "pcc_mean": _nan,
        "pcc_median": _nan,
        "scc_mean": _nan,
        "scc_median": _nan,
        "n_groups": 0,
        "n_groups_used": 0,
        "n_samples_used": 0,
    }
    if y_true_array.size == 0:
        return summary

    pcc_values: list[float] = []
    scc_values: list[float] = []
    samples_used = 0
    unique_groups, inverse = np.unique(group_array, return_inverse=True)
    summary["n_groups"] = int(unique_groups.size)

    for group_idx in range(unique_groups.size):
        mask = inverse == group_idx
        if mask.sum() < min_samples:
            continue
        true_g = y_true_array[mask]
        pred_g = y_pred_array[mask]
        if np.std(true_g) <= 0.0 or np.std(pred_g) <= 0.0:
            continue
        pcc, _ = pearsonr(true_g, pred_g)
        scc, _ = spearmanr(true_g, pred_g)
        if np.isfinite(pcc):
            pcc_values.append(float(pcc))
        if np.isfinite(scc):
            scc_values.append(float(scc))
        samples_used += int(mask.sum())

    if pcc_values:
        summary["pcc_mean"] = float(np.mean(pcc_values))
        summary["pcc_median"] = float(np.median(pcc_values))
    if scc_values:
        summary["scc_mean"] = float(np.mean(scc_values))
        summary["scc_median"] = float(np.median(scc_values))
    summary["n_groups_used"] = int(max(len(pcc_values), len(scc_values)))
    summary["n_samples_used"] = samples_used
    return summary


def _compute_grouped_metrics(
    *,
    y_true_array: np.ndarray,
    y_pred_array: np.ndarray,
    sample_metadata: pd.DataFrame | None,
) -> dict[str, float]:
    """Compute grouped PCC/SCC for every supported group column present in metadata."""
    grouped: dict[str, float] = {}
    if sample_metadata is None:
        return grouped
    if len(sample_metadata) != y_true_array.shape[0]:
        logging.warning(
            "Sample metadata length (%d) does not match prediction length (%d); "
            "skipping grouped metrics.",
            len(sample_metadata),
            y_true_array.shape[0],
        )
        return grouped

    for group_col, prefix in _GROUPED_CORRELATION_GROUPS:
        if group_col not in sample_metadata.columns:
            continue
        summary = compute_grouped_correlation(
            y_true_array,
            y_pred_array,
            sample_metadata[group_col],
        )
        for key, value in summary.items():
            grouped[f"{prefix}_{key}"] = value
    return grouped


def _log_grouped_metrics(grouped_metrics: dict[str, float]) -> None:
    """Emit one log line per grouped-correlation family that actually fired."""
    for _, prefix in _GROUPED_CORRELATION_GROUPS:
        n_used = grouped_metrics.get(f"{prefix}_n_groups_used")
        if not n_used:
            continue
        logging.info(
            "Grouped (%s): PCC_mean=%.4f PCC_median=%.4f SCC_mean=%.4f SCC_median=%.4f "
            "groups_used=%d/%d samples_used=%d",
            prefix,
            grouped_metrics.get(f"{prefix}_pcc_mean", float("nan")),
            grouped_metrics.get(f"{prefix}_pcc_median", float("nan")),
            grouped_metrics.get(f"{prefix}_scc_mean", float("nan")),
            grouped_metrics.get(f"{prefix}_scc_median", float("nan")),
            int(n_used),
            int(grouped_metrics.get(f"{prefix}_n_groups", 0)),
            int(grouped_metrics.get(f"{prefix}_n_samples_used", 0)),
        )


def evaluate_test_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    comet: object | None = None,
    *,
    split_type: str = "unknown",
    trainable_encoder_layers: int = 0,
    data_source: str = "unknown",
    fold_idx: int | str | None = None,
    output_dir: Path | str | None = None,
    sample_metadata: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Evaluate predictions and optionally log/visualize metrics."""
    y_true_array = _convert_1d_numpy(y_true)
    y_pred_array = _convert_1d_numpy(y_pred)
    metrics = compute_metrics(y_true_array, y_pred_array)

    grouped_metrics = _compute_grouped_metrics(
        y_true_array=y_true_array,
        y_pred_array=y_pred_array,
        sample_metadata=sample_metadata,
    )
    metrics.update(grouped_metrics)

    logging.info(
        "Test results: RMSE=%.4f, MAE=%.4f, R2=%.4f, PCC=%.4f, SCC=%.4f",
        metrics["rmse"], metrics["mae"], metrics["r2"], metrics["pcc"], metrics["scc"],
    )
    _log_grouped_metrics(grouped_metrics)

    if comet is not None:
        comet.log_metrics(metrics)

    if output_dir is not None:
        try:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            prediction_df = _build_prediction_artifact(
                y_true_array=y_true_array,
                y_pred_array=y_pred_array,
                split_type=split_type,
                fold_idx=fold_idx,
                sample_metadata=sample_metadata,
            )
            prediction_df.to_csv(out / "sample_predictions.csv", index=False)
        except Exception as exc:
            logging.warning("Failed to save per-sample predictions: %s", exc)

    try:
        from src.evaluation.visualization import visualize_results

        visualize_results(
            y_true_array,
            y_pred_array,
            metrics,
            split_type=split_type,
            trainable_layers=trainable_encoder_layers,
            data_source=data_source,
            fold_idx=fold_idx,
            output_dir=output_dir,
        )
    except ImportError as exc:
        logging.warning("Skipping result visualization: %s", exc)

    return metrics


def _convert_1d_numpy(values) -> np.ndarray:
    """Flatten supported inputs into a 1D numpy array."""
    if isinstance(values, (pd.DataFrame, pd.Series)):
        values = values.to_numpy()
    return np.asarray(values).reshape(-1)


def _build_prediction_artifact(
    *,
    y_true_array: np.ndarray,
    y_pred_array: np.ndarray,
    split_type: str,
    fold_idx: int | str | None,
    sample_metadata: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build the aligned per-sample prediction artifact."""
    if sample_metadata is not None:
        prediction_df = sample_metadata.reset_index(drop=True).copy()
        if len(prediction_df) != len(y_true_array):
            logging.warning(
                "Prediction metadata length mismatch (%d != %d); writing predictions without metadata.",
                len(prediction_df),
                len(y_true_array),
            )
            prediction_df = pd.DataFrame(index=range(len(y_true_array)))
    else:
        prediction_df = pd.DataFrame(index=range(len(y_true_array)))

    if "fold" not in prediction_df.columns:
        prediction_df.insert(0, "fold", fold_idx)
    if "split_type" not in prediction_df.columns:
        prediction_df.insert(1, "split_type", split_type)

    prediction_df["y_true"] = y_true_array
    prediction_df["y_pred"] = y_pred_array
    prediction_df["abs_error"] = np.abs(y_true_array - y_pred_array)
    return prediction_df
