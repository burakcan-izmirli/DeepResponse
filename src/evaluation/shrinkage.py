"""Drug-mean shrinkage of predictions, and the validation choice of its strength."""

from __future__ import annotations

import logging

import numpy as np

from src.dataset.base_dataset_strategy import BaseDatasetStrategy

logger = logging.getLogger(__name__)

ALPHA_STEP = 0.01
ALPHA_GRID = np.round(np.arange(0.0, 1.0 + ALPHA_STEP / 2, ALPHA_STEP), 2)

CHANNELS = ("native", "swa")
SELECTED_CHANNEL = "validation_selected"


def drug_identities(smiles) -> np.ndarray:
    """Canonical drug identity of every row, by the same rule the dataset splits use."""
    normalize = BaseDatasetStrategy._normalize_smiles_for_identity
    unique = {value: normalize(value) for value in {str(_decoded(value)) for value in smiles}}
    return np.asarray([unique[str(_decoded(value))] for value in smiles], dtype=object)


def _decoded(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def train_drug_means(identities, targets) -> dict[str, float]:
    """Mean response of each drug over the rows given, which must be one fold's training rows."""
    targets = np.asarray(targets, dtype=float).ravel()
    identities = np.asarray(identities, dtype=object).ravel()
    if identities.size != targets.size:
        raise ValueError(
            f"{identities.size} drug identities for {targets.size} targets."
        )
    totals: dict[str, list[float]] = {}
    for identity, target in zip(identities, targets):
        if np.isfinite(target):
            totals.setdefault(str(identity), []).append(float(target))
    return {identity: float(np.mean(values)) for identity, values in totals.items()}


def known_mask(identities, means: dict[str, float]) -> np.ndarray:
    """Rows whose drug was seen in training, so a training mean to shrink towards exists."""
    return np.asarray([str(identity) in means for identity in identities], dtype=bool)


def shrink(predictions, identities, means: dict[str, float], alpha: float) -> np.ndarray:
    """Pull each prediction towards its drug's training mean, leaving unseen drugs raw."""
    predictions = np.asarray(predictions, dtype=float)
    known = known_mask(identities, means)
    if known.size != predictions.shape[0]:
        raise ValueError(
            f"{known.size} drug identities for {predictions.shape[0]} prediction rows."
        )
    if not known.any():
        return predictions.copy()
    baseline = np.asarray(
        [means.get(str(identity), np.nan) for identity in identities], dtype=float
    )
    if predictions.ndim > 1:
        baseline = baseline.reshape(-1, *([1] * (predictions.ndim - 1)))
        known = known.reshape(-1, *([1] * (predictions.ndim - 1)))
    out = np.where(known, baseline + float(alpha) * (predictions - baseline), predictions)
    return out.astype(float)


def rmse(predictions, targets) -> float:
    """Root mean squared error over the rows given."""
    predictions = np.asarray(predictions, dtype=float).ravel()
    targets = np.asarray(targets, dtype=float).ravel()
    return float(np.sqrt(np.mean((predictions - targets) ** 2)))


def select_alpha(predictions, identities, means: dict[str, float], targets) -> tuple[float, float]:
    """Choose a fold's alpha on its validation rows, and report the RMSE it reaches."""
    if not known_mask(identities, means).any():
        return 1.0, rmse(predictions, targets)
    scores = [
        rmse(shrink(predictions, identities, means, alpha), targets) for alpha in ALPHA_GRID
    ]
    best = int(np.argmin(scores))
    return float(ALPHA_GRID[best]), float(scores[best])


def select_channel(validation_rmse: dict[str, float]) -> str:
    """Name the candidate with the lowest validation RMSE, ties going to the earlier candidate."""
    if not validation_rmse:
        raise ValueError("No candidate was scored, so none can be selected.")
    return min(validation_rmse, key=lambda name: (validation_rmse[name], name))


def build_metadata(
    *,
    means: dict[str, float],
    candidates: dict[str, dict],
    selected: str,
    fold_idx: int,
    partition_seed: int,
    train_rows: int,
    validation_rows: int,
) -> dict:
    """Assemble what a run must store for its shrinkage to be reproduced elsewhere."""
    return {
        "format_version": 1,
        "selected": selected,
        "alpha": float(candidates[selected]["alpha"]),
        "checkpoint": str(candidates[selected]["checkpoint"]),
        "candidates": candidates,
        "alpha_grid": [0.0, 1.0, ALPHA_STEP],
        "selection_metric": "validation_rmse",
        "drug_means": {str(key): float(value) for key, value in means.items()},
        "fold": int(fold_idx),
        "partition_seed": int(partition_seed),
        "train_rows": int(train_rows),
        "validation_rows": int(validation_rows),
    }


def candidate_for_channel(record: dict, channel: str) -> dict:
    """The stored candidate that belongs to the weights of one channel, with its own alpha."""
    candidates = record.get("candidates") or {}
    if channel == SELECTED_CHANNEL:
        name = str(record["selected"])
    elif channel in CHANNELS:
        name = f"{channel}+shrinkage"
    else:
        raise ValueError(f"Unknown checkpoint channel {channel!r}.")
    if name not in candidates:
        raise KeyError(
            f"The shrinkage record holds no {name!r} candidate, so no alpha was measured for "
            f"the {channel!r} weights. Stored candidates: {sorted(candidates)}."
        )
    return {"name": name, **candidates[name]}


def apply_metadata(
    predictions,
    smiles,
    record: dict,
    channel: str = SELECTED_CHANNEL,
) -> tuple[np.ndarray, int, int, dict]:
    """Shrink one fold's predictions with the alpha measured for the loaded weights."""
    means = {str(key): float(value) for key, value in (record.get("drug_means") or {}).items()}
    if not means:
        raise ValueError("The shrinkage record carries no drug means.")
    candidate = candidate_for_channel(record, channel)
    identities = drug_identities(smiles)
    known = known_mask(identities, means)
    shrunk = shrink(predictions, identities, means, float(candidate["alpha"]))
    return shrunk, int(known.sum()), int((~known).sum()), candidate
