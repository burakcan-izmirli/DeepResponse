"""Predict drug response for compounds on selected cell lines with trained checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config.constants import PROJECT_ROOT
from dataset_creator.common.common_dataset_creator import BaseDatasetCreator
from src.dataset.base_dataset_strategy import (
    CELL_FEATURES_FILENAME,
    GENE_AXIS_FILENAME,
    OMICS_ORDER,
    load_omics_features,
    normalize_cell_features,
    parse_omics_mask,
)
from src.evaluation import shrinkage as drug_mean_shrinkage
from src.inference.checkpoints import (
    SHRINKAGE_FILENAME,
    build_model,
    channel_of_checkpoint,
    discover_fold_checkpoints,
    file_sha256,
    fold_shrinkage_record,
    load_checkpoint_weights,
)
from src.models.pretrained_model import (
    MODEL_FILENAME,
    PretrainedModel,
    build_pretrained_model,
    load_pretrained_model,
)
from src.strategy_resolver import StrategyResolver
from src.training.base_training_strategy import BaseTrainingStrategy

try:
    from rdkit import Chem
except ImportError:
    Chem = None

try:
    import selfies as sf
except ImportError:
    sf = None

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 256

clean_string = BaseDatasetCreator.clean_string
normalize_smiles_text = BaseDatasetCreator.normalize_smiles_text

_MAPPING_CSV_PATH = PROJECT_ROOT / "dataset_creator" / "common" / "curation" / "reference_cell_line_list.csv"

_FOLD_ITERATORS = {
    "random": "_iter_kfold_splits",
    "drug_stratified": "_iter_drug_kfold_splits",
    "cell_stratified": "_iter_cell_kfold_splits",
    "drug_cell_stratified": "_iter_drug_cell_kfold_splits",
}


def validate_run_supported(config: SimpleNamespace) -> None:
    """Reject run configurations whose inference inputs cannot be reconstructed."""
    if bool(getattr(config, "use_pathway_input", False)):
        raise ValueError(
            "This run was trained with use_pathway_input=True, and inference has no pathway "
            "vector for a new compound, so its predictions cannot be reproduced. Use "
            "a run trained without pathway input."
        )


def build_dataset_strategy(config: SimpleNamespace):
    """Instantiate the dataset strategy of a run exactly as the training pipeline does."""
    split_type = str(config.split_type)
    if split_type not in _FOLD_ITERATORS:
        raise ValueError(
            f"Inference supports {sorted(_FOLD_ITERATORS)}; run uses split_type={split_type!r}."
        )
    return StrategyResolver(config).get_split_strategy()["dataset"]


def statistics_cache_key(config: SimpleNamespace, strategy) -> dict:
    """Describe every input that determines the per-fold cell statistics of a run."""
    processed_dir = Path(strategy.data_path).parent
    paths = [Path(strategy.data_path), processed_dir / CELL_FEATURES_FILENAME]
    inputs = {}
    if getattr(config, "pretrained_model", None):
        model = Path(config.pretrained_model)
        inputs["pretrained_model"] = file_sha256(model / MODEL_FILENAME if model.is_dir() else model)
        paths.append(processed_dir / GENE_AXIS_FILENAME)
        paths.extend(processed_dir / f"{name}.csv" for name in OMICS_ORDER)
    for path in paths:
        inputs[path.name] = file_sha256(path) if path.exists() else "missing"
    return {
        "data_source": str(config.data_source),
        "split_type": str(config.split_type),
        "split_order": str(strategy.split_order),
        "training_mode": str(strategy.training_mode),
        "partition_seed": int(config.random_state),
        "n_splits": int(strategy.n_splits),
        "hard_validation": bool(strategy.hard_validation),
        "ood_weighting": bool(strategy.ood_weighting),
        "residual_target": bool(strategy.residual_target),
        "omics_mask": [float(value) for value in strategy._omics_mask.flatten()],
        "use_pathway_target_features": bool(strategy.use_pathway_target_features),
        "inputs": inputs,
    }


def fold_cell_feature_statistics(
    config: SimpleNamespace,
    cache_dir: Path | None = None,
) -> tuple[object, list[dict]]:
    """Replay a run's partition to recover the per-fold training-cell mean and standard deviation."""
    strategy = build_dataset_strategy(config)
    random_state = int(config.random_state)

    cache_path = None
    cache_key = None
    if cache_dir is not None:
        cache_key = statistics_cache_key(config, strategy)
        digest = hashlib.sha256(
            json.dumps(cache_key, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        cache_path = Path(cache_dir) / (
            f"fold_cell_stats_{config.data_source}_{config.split_type}_"
            f"seed{random_state}_{digest}.npz"
        )

    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        n_folds = sum(1 for key in cached.files if key.startswith("mean"))
        expected = {"__key__", "target_transform"} | {
            f"{prefix}{i}" for prefix in ("mean", "std", "target_mean") for i in range(1, n_folds + 1)
        }
        stored_key = (
            json.loads(str(cached["__key__"].item())) if "__key__" in cached.files else None
        )
        if stored_key != cache_key or not expected.issubset(set(cached.files)):
            logger.warning("Ignoring %s: it does not match this run's cache key.", cache_path)
        else:
            logger.info("Loaded %d cached fold statistics from %s", n_folds, cache_path)
            return strategy, [
                {
                    "mean": cached[f"mean{i}"],
                    "std": cached[f"std{i}"],
                    "target_transform": str(cached["target_transform"].item()),
                    "target_mean": float(cached[f"target_mean{i}"]),
                }
                for i in range(1, n_folds + 1)
            ]

    dataset_dict = strategy.read_and_shuffle_dataset(random_state)
    dataset_df = strategy._filter_cells_by_active_mask(dataset_dict["dataset"])
    iterate_folds = getattr(strategy, _FOLD_ITERATORS[str(config.split_type)])

    statistics = []
    random_split = config.split_type == "random"
    if random_split:
        _, all_cells = strategy.create_drug_cell_dataset(dataset_df)
    for fold_idx, _, x_train, x_val, x_test, y_train, y_val, y_test in iterate_folds(dataset_df, random_state):
        if random_split:
            mean, std = strategy._compute_cell_feature_stats(all_cells, x_train["cell_line_name"])
        else:
            _, train_cells = strategy.create_drug_cell_dataset(dataset_df.loc[x_train.index])
            mean, std = strategy._compute_cell_feature_stats(train_cells)
        *_, transform_metadata = strategy._maybe_apply_target_transform(
            x_train, y_train, x_val, y_val, x_test, y_test
        )
        transform = str(transform_metadata.get("target_transform", "none")).lower()
        target_mean = float(transform_metadata.get("target_mean", 0.0))
        if transform == "residual" and not np.isfinite(target_mean):
            raise ValueError(
                f"Fold {fold_idx} trained on residual targets but its training mean could not be "
                "recovered, so predictions cannot be returned on the pIC50 scale."
            )
        statistics.append(
            {
                "mean": np.asarray(mean),
                "std": np.asarray(std),
                "target_transform": transform,
                "target_mean": target_mean,
            }
        )
        logger.info("Captured training cell statistics for fold %d", fold_idx)

    if cache_path is not None and statistics:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            __key__=np.array(json.dumps(cache_key, sort_keys=True)),
            target_transform=np.array(statistics[0]["target_transform"]),
            **{f"mean{i}": fold["mean"] for i, fold in enumerate(statistics, start=1)},
            **{f"std{i}": fold["std"] for i, fold in enumerate(statistics, start=1)},
            **{
                f"target_mean{i}": np.array(fold["target_mean"], dtype=np.float64)
                for i, fold in enumerate(statistics, start=1)
            },
        )
    return strategy, statistics


def resolve_cell_ids(
    names: list[str],
    known_ids: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Map cell-line display names or DepMap ids to (display name, DepMap id) pairs."""
    display_by_id: dict[str, str] = {}
    id_by_clean_name: dict[str, str] = {}
    if _MAPPING_CSV_PATH.exists():
        with _MAPPING_CSV_PATH.open(newline="", encoding="utf-8", errors="ignore") as handle:
            for row in csv.DictReader(handle):
                depmap_id = (row.get("depmap_id") or "").strip()
                display = (row.get("cell_line_name") or "").strip()
                if depmap_id and display:
                    display_by_id.setdefault(depmap_id, display)
                    id_by_clean_name.setdefault(clean_string(display), depmap_id)
    else:
        logger.warning("Cell-line mapping CSV not found: %s", _MAPPING_CSV_PATH)

    resolved: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name in names:
        value = str(name).strip()
        if known_ids is not None and value in known_ids:
            depmap_id = value
            display = display_by_id.get(value, value)
        elif value.upper().startswith("ACH-"):
            depmap_id = value
            display = display_by_id.get(value, value)
        else:
            depmap_id = id_by_clean_name.get(clean_string(value), "")
            if not depmap_id:
                raise KeyError(f"Cell line {value!r} is not in {_MAPPING_CSV_PATH}; pass its ACH id.")
            display = display_by_id.get(depmap_id, value)
        if depmap_id in seen:
            logger.warning("Cell line %s given more than once; keeping the first occurrence.", value)
            continue
        seen.add(depmap_id)
        resolved.append((display, depmap_id))
    return resolved


def dataset_cell_feature_path(config: SimpleNamespace) -> Path:
    """Return the processed cell-feature archive of a run's data source."""
    return StrategyResolver(config).get_data_dir() / CELL_FEATURES_FILENAME


def available_cell_ids(
    config: SimpleNamespace,
    extra_feature_paths: list[Path | str] | None = None,
) -> list[str]:
    """List every cell line that has omics features, for predicting on all of them."""
    override = StrategyResolver(config).get_cell_feature_overrides().get("cell_features_override")
    cell_ids = list(override or {})
    paths = [] if override is not None else [dataset_cell_feature_path(config)]
    paths.extend(Path(p) for p in (extra_feature_paths or []))
    for path in paths:
        if not path.exists():
            logger.warning("Cell feature file not found: %s", path)
            continue
        archive = np.load(path, allow_pickle=True)
        cell_ids.extend(name for name in archive.files if not name.startswith("__"))
    unique = list(dict.fromkeys(cell_ids))
    if not unique:
        raise KeyError(f"No cell lines with omics features for data source {config.data_source!r}.")
    logger.info("Found %d cell lines that have omics features", len(unique))
    return unique


def _training_gene_axis(features_path: Path) -> list[str] | None:
    """Return the gene order the training cell features were stored in, when recorded."""
    axis_path = features_path.with_name("gene_axis.csv")
    if axis_path.exists():
        return pd.read_csv(axis_path).iloc[:, 0].astype(str).tolist()
    if features_path.exists():
        archive = np.load(features_path, allow_pickle=True)
        if "__gene_axis__" in archive.files:
            return [str(gene) for gene in archive["__gene_axis__"].tolist()]
    return None


def _gene_axis_mismatch(path: Path, file_axis: list[str], reference_axis: list[str]) -> str:
    """Describe where a feature file's gene order departs from the training gene order."""
    if len(file_axis) != len(reference_axis):
        return (
            f"{path} lists {len(file_axis)} genes, but the training data has "
            f"{len(reference_axis)}."
        )
    position = next(i for i, (a, b) in enumerate(zip(file_axis, reference_axis)) if a != b)
    return (
        f"{path} orders its genes differently from the training data: position {position} "
        f"is {file_axis[position]!r}, expected {reference_axis[position]!r}."
    )


def _merge_cell(features: dict[str, np.ndarray], cell: str, matrix: np.ndarray) -> None:
    """Override only the finite values of a cell, retaining its other measurements."""
    if cell in features:
        if matrix.shape != features[cell].shape:
            raise ValueError(f"Feature sources disagree on the number of genes for {cell}.")
        matrix = np.where(np.isfinite(matrix), matrix, features[cell])
    features[cell] = matrix


def load_cell_features(
    config: SimpleNamespace,
    cell_ids: list[str],
    extra_feature_paths: list[Path | str] | None = None,
    override: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Collect untransformed omics features for the requested cell lines."""
    training_path = dataset_cell_feature_path(config)
    paths = [training_path] if override is None else []
    paths.extend(Path(path) for path in (extra_feature_paths or []))

    if override is None:
        reference_axis = _training_gene_axis(training_path)
    elif paths:
        reference_axis = load_pretrained_model(config.pretrained_model).gene_axis
    features: dict[str, np.ndarray] = {}
    for path in paths:
        if not path.exists():
            logger.warning("Cell feature file not found: %s", path)
            continue
        archive = np.load(path, allow_pickle=True)
        file_axis = (
            [str(gene) for gene in archive["__gene_axis__"].tolist()]
            if "__gene_axis__" in archive.files
            else None
        )
        if file_axis is not None and reference_axis is not None and file_axis != reference_axis:
            raise ValueError(_gene_axis_mismatch(path, file_axis, reference_axis))
        for cell_id in cell_ids:
            if cell_id in archive.files:
                array = np.asarray(archive[cell_id], dtype=np.float32)
                if array.ndim == 2 and array.shape[0] != 4 and array.shape[1] == 4:
                    array = array.T
                if array.ndim != 2 or array.shape[0] != 4:
                    raise ValueError(
                        f"{cell_id} in {path} has shape {array.shape}; expected 4 omics channels "
                        "by genes."
                    )
                if reference_axis is not None and array.shape[1] != len(reference_axis):
                    raise ValueError(
                        f"{cell_id} in {path} has {array.shape[1]} genes, but the training data "
                        f"has {len(reference_axis)}."
                    )
                if file_axis is None and path != training_path:
                    logger.warning(
                        "%s stores no __gene_axis__; the gene order of %s is assumed to match "
                        "the training data.", path, cell_id,
                    )
                _merge_cell(features, cell_id, array)

    if override is not None:
        for cell_id in cell_ids:
            if cell_id in override:
                _merge_cell(features, cell_id, override[cell_id])
    missing = [cell_id for cell_id in cell_ids if cell_id not in features]
    if missing:
        raise KeyError(f"No omics features for {missing}; add a file with --extra-cell-features.")
    return features


def _rejection_reason(smiles: str | None, require_selfies: bool) -> str | None:
    """Return why a compound cannot be encoded, or None when it can be."""
    if not smiles or Chem is None or Chem.MolFromSmiles(smiles) is None:
        return "SMILES could not be parsed by RDKit"
    if require_selfies:
        if sf is None:
            return "SELFIES is not installed, so the SELFormer view cannot be encoded"
        try:
            encoded = sf.encoder(smiles)
        except Exception as exc:
            return f"SELFIES conversion failed ({type(exc).__name__})"
        if not encoded:
            return "SELFIES conversion returned no string"
    return None


def load_compound_library(
    path: Path | str,
    smiles_column: str = "smiles",
    id_column: str | None = None,
    name_column: str | None = None,
    require_selfies: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a compound library CSV, returning its canonicalised compounds and the rejected rows."""
    library = pd.read_csv(path)
    for column in (smiles_column, id_column, name_column):
        if column is not None and column not in library.columns:
            raise KeyError(f"{path} has no column {column!r}; columns are {list(library.columns)}.")
    library = library.rename(columns={smiles_column: "smiles"})
    if id_column:
        library = library.rename(columns={id_column: "compound_id"})
    if name_column:
        library = library.rename(columns={name_column: "compound_name"})
    return prepare_compound_library(library, require_selfies=require_selfies, source=str(path))


def compound_library_from_records(
    records: list[dict],
    require_selfies: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a compound library from the compounds listed in a configuration file."""
    if not records:
        raise ValueError("The configured compound list is empty.")
    rows = []
    for position, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise TypeError(f"Compound {position} is {type(record).__name__}, expected an object.")
        unknown = set(record) - {"id", "name", "smiles"}
        if unknown:
            raise KeyError(
                f"Compound {position} has unsupported keys {sorted(unknown)}; use id, name and smiles."
            )
        if "smiles" not in record:
            raise KeyError(f"Compound {position} has no 'smiles' entry.")
        rows.append(
            {
                key: record[source]
                for key, source in (("compound_id", "id"), ("compound_name", "name"), ("smiles", "smiles"))
                if source in record
            }
        )
    return prepare_compound_library(
        pd.DataFrame(rows), require_selfies=require_selfies, source="the configured compound list"
    )


def prepare_compound_library(
    library: pd.DataFrame,
    require_selfies: bool = False,
    source: str = "the compound library",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Canonicalise compound SMILES and split off the rows no drug encoder can represent."""
    library = library.reset_index(drop=True).copy()
    if "smiles" not in library.columns:
        raise KeyError(f"{source} has no SMILES column.")
    if "compound_id" not in library.columns:
        library["compound_id"] = [f"CMP{i:06d}" for i in range(1, len(library) + 1)]

    original = library["smiles"].astype(str).tolist()
    canonical: list[str | None] = []
    rejected_rows: list[int] = []
    reasons: list[str] = []
    for row, value in enumerate(original):
        normalized = normalize_smiles_text(value)
        reason = _rejection_reason(normalized, require_selfies)
        if reason is not None:
            canonical.append(None)
            rejected_rows.append(row)
            reasons.append(reason)
        else:
            canonical.append(normalized)

    rejected = library.iloc[rejected_rows].copy()
    if not rejected.empty:
        rejected["rejection_reason"] = reasons
        logger.warning(
            "Rejected %d compounds the drug encoders cannot represent: %s",
            len(rejected),
            ", ".join(f"{original[row]} ({reason})" for row, reason in zip(rejected_rows[:5], reasons[:5])),
        )

    library["smiles"] = canonical
    library = library[library["smiles"].notna()].reset_index(drop=True)
    if library.empty:
        raise ValueError(f"No usable SMILES in {source}.")
    return library, rejected.reset_index(drop=True)


@torch.no_grad()
def encode_chunk(
    model: nn.Module,
    smiles: list[str],
    rows: list[int],
    device: str,
) -> tuple[torch.Tensor | None, list[int], list[int]]:
    """Embed one chunk of SMILES, falling back to single compounds when the chunk fails."""
    embeddings: list[torch.Tensor] = []
    encoded_rows: list[int] = []
    failed_rows: list[int] = []
    encode = model.drug_encoder.encode_smiles
    try:
        embeddings.append(encode(smiles).to(device))
        encoded_rows.extend(rows)
    except Exception:
        for row, single in zip(rows, smiles):
            try:
                embeddings.append(encode([single]).to(device))
                encoded_rows.append(row)
            except Exception as exc:
                failed_rows.append(row)
                logger.warning("Drug encoder could not embed row %d (%s)", row, exc)
    if not embeddings:
        return None, encoded_rows, failed_rows
    return torch.cat(embeddings, dim=0), encoded_rows, failed_rows


@torch.no_grad()
def predict_compound_cell_grid(
    model: nn.Module,
    smiles: list[str],
    cell_features: torch.Tensor,
    device: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Predict every (compound, cell line) pair for one loaded checkpoint, one chunk at a time."""
    n_cells = int(cell_features.shape[0])
    predictions = np.full((len(smiles), n_cells), np.nan, dtype=np.float32)
    encoded_rows: list[int] = []
    failed_rows: list[int] = []
    chunk_size = max(1, int(batch_size))

    for start in range(0, len(smiles), chunk_size):
        chunk = smiles[start : start + chunk_size]
        rows = list(range(start, start + len(chunk)))
        embeddings, chunk_encoded, chunk_failed = encode_chunk(model, chunk, rows, device)
        encoded_rows.extend(chunk_encoded)
        failed_rows.extend(chunk_failed)
        if embeddings is None:
            continue
        chunk_rows = np.asarray(chunk_encoded)
        for cell_idx in range(n_cells):
            repeated = cell_features[cell_idx].unsqueeze(0).expand(
                embeddings.shape[0], -1, -1
            ).contiguous()
            outputs = model.forward(embeddings, repeated).cpu().numpy().reshape(-1)
            predictions[chunk_rows, cell_idx] = outputs
        del embeddings

    if not encoded_rows:
        raise RuntimeError("The drug encoder could not embed any library compound.")
    return predictions, encoded_rows, failed_rows


def apply_fold_shrinkage(
    run_dir,
    fold_idx: int,
    predictions: np.ndarray,
    smiles,
    channel: str = "native",
) -> dict:
    """Shrink one fold's predictions with the alpha measured for the checkpoint in use."""
    record = fold_shrinkage_record(run_dir, fold_idx)
    if record is None:
        raise FileNotFoundError(
            f"--shrinkage needs {Path(run_dir) / 'results' / str(fold_idx) / SHRINKAGE_FILENAME}, "
            "which only a run trained with --drug_mean_shrinkage writes. Predict without "
            "--shrinkage, or retrain with the option to fit alpha on that run's validation rows."
        )
    shrunk, known, unknown, candidate = drug_mean_shrinkage.apply_metadata(
        predictions, smiles, record, channel
    )
    logger.info(
        "Fold %d shrinkage: alpha %.2f from %s, %d compounds seen in training and %d left raw",
        fold_idx,
        float(candidate["alpha"]),
        candidate["name"],
        known,
        unknown,
    )
    return {
        "predictions": shrunk,
        "shrinkage_applied": True,
        "shrinkage_channel": str(channel),
        "shrinkage_alpha": float(candidate["alpha"]),
        "shrinkage_selected": str(candidate["name"]),
        "shrinkage_known_compounds": known,
        "shrinkage_unknown_compounds": unknown,
    }


def predict_with_run(
    config: SimpleNamespace,
    run_dir: Path,
    library: pd.DataFrame,
    cells: list[tuple[str, str]],
    device: str,
    checkpoints: list[tuple[int, Path]] | None = None,
    cache_dir: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    extra_feature_paths: list[Path | str] | None = None,
    shrinkage: bool = False,
    checkpoint_channel: str | None = None,
) -> tuple[list[np.ndarray], list[dict]]:
    """Predict every compound-cell pair with each fold checkpoint of one training run."""
    validate_run_supported(config)
    checkpoints = checkpoints or discover_fold_checkpoints(run_dir, checkpoint_channel or "native")
    strategy, statistics = fold_cell_feature_statistics(config, cache_dir=cache_dir)

    cell_ids = [depmap_id for _display, depmap_id in cells]
    raw_features = load_cell_features(config, cell_ids, extra_feature_paths, strategy.cell_features_override)
    n_genes = int(next(iter(raw_features.values())).shape[-1])
    model = build_model(config, (4, n_genes), device)
    smiles = library["smiles"].astype(str).tolist()

    fold_predictions: list[np.ndarray] = []
    records: list[dict] = []
    for fold_idx, checkpoint_path in checkpoints:
        if not 1 <= fold_idx <= len(statistics):
            raise IndexError(
                f"Checkpoint {checkpoint_path} is fold {fold_idx}, which is outside the "
                f"{len(statistics)} folds recovered from the partition; fold indices start at 1."
            )
        fold_statistics = statistics[fold_idx - 1]
        expected_shape = tuple(np.shape(fold_statistics["mean"]))
        for cell_id in cell_ids:
            if raw_features[cell_id].shape != expected_shape:
                raise ValueError(
                    f"{cell_id} features have shape {raw_features[cell_id].shape}, but fold "
                    f"{fold_idx} was trained on (channels, genes) = {expected_shape}."
                )
        transformed = strategy._apply_cell_feature_transform(
            dict(raw_features), fold_statistics["mean"], fold_statistics["std"]
        )
        cell_matrix = torch.tensor(
            np.stack([transformed[cell_id] for cell_id in cell_ids]), device=device
        ).float()

        metadata = load_checkpoint_weights(model, checkpoint_path)
        predictions, encoded_rows, failed_rows = predict_compound_cell_grid(
            model,
            smiles,
            cell_matrix,
            device,
            batch_size=batch_size,
        )
        predictions = BaseTrainingStrategy._apply_target_inverse_transform(
            predictions, fold_statistics
        )
        channel = (
            drug_mean_shrinkage.SELECTED_CHANNEL
            if checkpoint_channel == drug_mean_shrinkage.SELECTED_CHANNEL
            else channel_of_checkpoint(checkpoint_path)
        )
        shrinkage_record = {"shrinkage_applied": False}
        if shrinkage:
            shrinkage_record = apply_fold_shrinkage(
                run_dir, fold_idx, predictions, smiles, channel
            )
            predictions = shrinkage_record.pop("predictions")
        fold_predictions.append(predictions)
        non_finite_predicted = int(
            (~np.isfinite(predictions[np.asarray(encoded_rows)])).sum()
        ) if encoded_rows else 0
        records.append(
            {
                "run": Path(run_dir).name,
                "partition_seed": int(config.random_state),
                "fold": fold_idx,
                "checkpoint": str(checkpoint_path),
                "checkpoint_channel": channel,
                "checkpoint_sha256": file_sha256(checkpoint_path),
                "epoch": metadata.get("epoch"),
                "library_compounds": len(smiles),
                "encoded_compounds": len(encoded_rows),
                "unencodable_compounds": len(failed_rows),
                "unencodable_rows": failed_rows,
                "non_finite_predictions": non_finite_predicted,
                **shrinkage_record,
            }
        )
        logger.info(
            "Fold %d done: %d/%d compounds encoded, %d unencodable, %d non-finite predictions",
            fold_idx,
            len(encoded_rows),
            len(smiles),
            len(failed_rows),
            non_finite_predicted,
        )
    return fold_predictions, records


def resolve_inference_omics_mask(
    pretrained: PretrainedModel,
    omics_mask: str | None = None,
) -> list[float]:
    """Resolve the omics mask a prediction reads, which can only narrow the model's own."""
    trained = [float(value) for value in pretrained.omics_mask]
    if omics_mask is None:
        return trained
    requested = [float(value) for value in parse_omics_mask(omics_mask)]
    enabled = [
        OMICS_ORDER[i] for i, (want, have) in enumerate(zip(requested, trained))
        if want != 0.0 and have == 0.0
    ]
    if enabled:
        raise ValueError(
            f"This model was trained with omics mask {trained}, so {', '.join(enabled)} carries "
            "no trained weights and cannot be switched on."
        )
    return requested


def pretrained_cell_features(
    pretrained: PretrainedModel,
    omics_dir: Path | str | None = None,
    feature_paths: list[Path | str] | None = None,
    omics_mask: list[float] | None = None,
) -> dict[str, np.ndarray]:
    """Collect untransformed cell features for a pretrained model from the user's own files."""
    features: dict[str, np.ndarray] = {}
    for path in feature_paths or []:
        archive = np.load(Path(path), allow_pickle=True)
        file_axis = (
            [str(gene) for gene in archive["__gene_axis__"].tolist()]
            if "__gene_axis__" in archive.files
            else None
        )
        if file_axis is not None and file_axis != pretrained.gene_axis:
            raise ValueError(_gene_axis_mismatch(Path(path), file_axis, pretrained.gene_axis))
        if file_axis is None:
            logger.warning(
                "%s stores no __gene_axis__; its gene order is assumed to match the model's.", path
            )
        for key in archive.files:
            if key.startswith("__"):
                continue
            array = np.asarray(archive[key], dtype=np.float32)
            if array.ndim == 2 and array.shape[0] != 4 and array.shape[1] == 4:
                array = array.T
            if array.shape != pretrained.cell_feature_mean.shape:
                raise ValueError(
                    f"{key} in {path} has shape {array.shape}, but the model was trained on "
                    f"{pretrained.cell_feature_mean.shape}."
                )
            _merge_cell(features, str(key), array)

    mask = pretrained.omics_mask if omics_mask is None else omics_mask
    if omics_dir is not None:
        supplied = load_omics_features(str(omics_dir), pretrained.gene_axis, mask)
        if supplied is None:
            raise ValueError(
                f"{omics_dir} holds none of the omics tables this model reads: "
                + ", ".join(
                    f"{name}.csv"
                    for name, value in zip(OMICS_ORDER, mask)
                    if value != 0.0
                )
            )
        for cell, matrix in supplied.items():
            _merge_cell(features, cell, matrix)
    if not features:
        raise ValueError(
            "Give the cell lines' omics with --omics-dir or --extra-cell-features."
        )
    return features


@torch.no_grad()
def apply_pretrained_shrinkage(
    pretrained: PretrainedModel,
    predictions: np.ndarray,
    smiles,
    omics_mask: list[float] | None,
) -> dict:
    """Shrink a pretrained model's predictions with the alpha its own training run chose."""
    record = pretrained.drug_mean_shrinkage
    if not record:
        raise ValueError(
            f"{pretrained.directory} carries no shrinkage metadata, so --shrinkage has no alpha "
            "and no training drug means to use. It was exported either before this option "
            "existed or from a run without --drug_mean_shrinkage."
        )
    if omics_mask is not None and [float(v) for v in omics_mask] != [
        float(v) for v in pretrained.omics_mask
    ]:
        logger.warning(
            "--omics-mask %s differs from the %s the model was trained and its alpha fitted "
            "under. Shrinkage is applied as stored, but alpha describes the model's accuracy "
            "on the training mask, so check it before trusting the calibration.",
            omics_mask,
            pretrained.omics_mask,
        )
    shrunk, known, unknown, candidate = drug_mean_shrinkage.apply_metadata(
        predictions, smiles, record, drug_mean_shrinkage.SELECTED_CHANNEL
    )
    logger.info(
        "Pretrained shrinkage: alpha %.2f from %s, %d compounds seen in training and %d left raw",
        float(candidate["alpha"]),
        candidate["name"],
        known,
        unknown,
    )
    return {
        "predictions": shrunk,
        "shrinkage_applied": True,
        "shrinkage_alpha": float(candidate["alpha"]),
        "shrinkage_selected": str(candidate["name"]),
        "shrinkage_known_compounds": known,
        "shrinkage_unknown_compounds": unknown,
    }


def predict_with_pretrained_model(
    pretrained: PretrainedModel,
    library: pd.DataFrame,
    cells: list[tuple[str, str]],
    raw_features: dict[str, np.ndarray],
    device: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    omics_mask: list[float] | None = None,
    shrinkage: bool = False,
) -> tuple[list[np.ndarray], list[dict]]:
    """Predict every compound-cell pair with a pretrained model and its stored statistics."""
    model = build_pretrained_model(pretrained, device)
    mask = np.asarray(
        pretrained.omics_mask if omics_mask is None else omics_mask, dtype=np.float32
    ).reshape(-1, 1)
    cell_ids = [depmap_id for _display, depmap_id in cells]
    missing = [cell_id for cell_id in cell_ids if cell_id not in raw_features]
    if missing:
        raise KeyError(f"No omics features for {missing}.")

    transformed = np.stack(
        [
            normalize_cell_features(
                raw_features[cell_id],
                pretrained.cell_feature_mean,
                pretrained.cell_feature_std,
                mask,
            )
            for cell_id in cell_ids
        ]
    )
    cell_matrix = torch.tensor(transformed, device=device).float()
    smiles = library["smiles"].astype(str).tolist()
    predictions, encoded_rows, failed_rows = predict_compound_cell_grid(
        model, smiles, cell_matrix, device, batch_size=batch_size
    )
    predictions = BaseTrainingStrategy._apply_target_inverse_transform(
        predictions,
        {
            "target_transform": pretrained.target_transform,
            "target_mean": pretrained.target_mean,
        },
    )
    shrinkage_record = {"shrinkage_applied": False}
    if shrinkage:
        shrinkage_record = apply_pretrained_shrinkage(pretrained, predictions, smiles, omics_mask)
        predictions = shrinkage_record.pop("predictions")
    non_finite_predicted = int(
        (~np.isfinite(predictions[np.asarray(encoded_rows)])).sum()
    ) if encoded_rows else 0
    record = {
        **shrinkage_record,
        "model": str(pretrained.directory),
        "model_sha256": file_sha256(pretrained.directory / "model.pt"),
        "library_compounds": len(smiles),
        "encoded_compounds": len(encoded_rows),
        "unencodable_compounds": len(failed_rows),
        "unencodable_rows": failed_rows,
        "non_finite_predictions": non_finite_predicted,
    }
    logger.info(
        "Pretrained model done: %d/%d compounds encoded, %d unencodable",
        len(encoded_rows),
        len(smiles),
        len(failed_rows),
    )
    return [predictions], [record]


def assemble_prediction_table(
    library: pd.DataFrame,
    cells: list[tuple[str, str]],
    fold_predictions: list[np.ndarray],
) -> pd.DataFrame:
    """Average the checkpoints that predicted a compound on every selected cell line."""
    stacked = np.stack(fold_predictions)
    contributes = np.isfinite(stacked).all(axis=2)
    contributing = contributes.sum(axis=0)
    usable = np.where(contributes[:, :, None], stacked, 0.0)
    totals = usable.sum(axis=0)
    divisor = contributing[:, None]
    ensemble = np.divide(
        totals,
        divisor,
        out=np.full_like(totals, np.nan),
        where=divisor > 0,
    )

    columns = [column for column in ("compound_id", "compound_name", "smiles") if column in library]
    cell_columns = pd.DataFrame(
        ensemble,
        index=library.index,
        columns=[f"{display} ({depmap_id})" for display, depmap_id in cells],
    )
    summary = pd.DataFrame(
        {
            "mean_across_cells": ensemble.mean(axis=1),
            "checkpoints_used": contributing,
            "checkpoints_total": int(stacked.shape[0]),
        },
        index=library.index,
    )
    return pd.concat([library[columns], cell_columns, summary], axis=1)


def incomplete_compound_report(table: pd.DataFrame) -> pd.DataFrame:
    """List compounds whose ensemble value does not rest on every checkpoint."""
    incomplete = table[table["checkpoints_used"] < table["checkpoints_total"]]
    columns = [
        column
        for column in ("compound_id", "compound_name", "smiles", "checkpoints_used", "checkpoints_total", "mean_across_cells")
        if column in table
    ]
    return incomplete[columns].copy()
