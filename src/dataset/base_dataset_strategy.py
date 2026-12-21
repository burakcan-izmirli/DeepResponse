"""Base dataset strategy."""
from __future__ import annotations

import concurrent.futures
import logging
import os
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from config.constants import (
    DEFAULT_NUM_WORKERS,
    PATHWAY_TARGET_FEATURES_FILENAME,
    TRAINING_MODES,
    VALIDATION_SPLIT_RATIO,
)
from dataset_creator.common.common_dataset_creator import BaseDatasetCreator
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

CELL_FEATURES_FILENAME = "cell_line_features.npz"
GENE_AXIS_FILENAME = "gene_axis.csv"
OMICS_ORDER = BaseDatasetCreator.OMICS_ORDER
PARALLEL_LOADER_WORKERS = 3


def _normalise_gene_name(name: object) -> str:
    """Normalise a gene name the way the dataset creators do."""
    text = str(name)
    if "(" in text:
        text = text.split("(")[0]
    if "_" in text:
        text = text.split("_")[0]
    return BaseDatasetCreator.clean_string(text)


def parse_omics_mask(omics_mask: str) -> List[int]:
    """Parse an omics mask of four 0/1 values, at least one of them active."""
    values = [int(value) for value in str(omics_mask).split(",")]
    if len(values) != len(OMICS_ORDER) or not all(value in (0, 1) for value in values):
        raise ValueError(
            f"An omics mask must be {len(OMICS_ORDER)} comma-separated 0/1 values, "
            f"got: '{omics_mask}'"
        )
    if sum(values) == 0:
        raise ValueError(f"An omics mask must keep at least one channel, got: '{omics_mask}'")
    return values


def _read_omics_table(path: str, gene_axis: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """Read one omics CSV of cell line rows and gene columns onto *gene_axis*."""
    # pandas otherwise renames repeated headers, e.g. GENE to GENE.1.
    header = pd.read_csv(path, header=None, nrows=1, dtype=str, keep_default_na=False).iloc[0]
    if header.duplicated().any():
        repeated = header[header.duplicated()].unique()[:5]
        raise ValueError(f"{path} contains duplicate column names: {', '.join(repeated)}")
    table = pd.read_csv(path)
    if table.empty or table.shape[1] < 2:
        raise ValueError(f"{path} must have a cell line column followed by one column per gene.")
    table = table.rename(columns={table.columns[0]: "cell_line_name"})
    table["cell_line_name"] = table["cell_line_name"].astype(str).str.strip()
    duplicated_cells = int(table["cell_line_name"].duplicated().sum())
    if duplicated_cells:
        raise ValueError(
            f"{path} lists {duplicated_cells} cell line(s) more than once; "
            "give one row per cell line."
        )
    table = table.set_index("cell_line_name").apply(pd.to_numeric, errors="coerce")

    axis_keys = [_normalise_gene_name(gene) for gene in gene_axis]
    column_keys = [_normalise_gene_name(name) for name in table.columns]
    duplicated_genes = len(column_keys) - len(set(column_keys))
    if duplicated_genes:
        logging.warning("%s has %d gene(s) in more than one column; averaging each.", path, duplicated_genes)
    collapsed = table.T.groupby(column_keys).mean().T
    matched = len(set(axis_keys) & set(collapsed.columns))
    if not matched:
        raise ValueError(
            f"None of the {len(gene_axis)} genes the model was trained on appear in {path}; "
            "give gene symbols as column names."
        )
    logging.info(
        "%s: %d cell lines, %d of %d model genes matched; the rest take the training mean.",
        path, len(collapsed), matched, len(gene_axis),
    )
    return collapsed.reindex(columns=axis_keys), list(collapsed.index)


def load_omics_features(
    data_dir: str,
    gene_axis: List[str],
    omics_mask: np.ndarray,
) -> Optional[Dict[str, np.ndarray]]:
    """Assemble cell features from the per-channel omics CSVs a user supplies in *data_dir*."""
    active = [i for i, value in enumerate(np.asarray(omics_mask).flatten()) if value > 0]
    paths = {i: os.path.join(data_dir, f"{OMICS_ORDER[i]}.csv") for i in active}
    present = {i: path for i, path in paths.items() if os.path.exists(path)}
    if not present:
        return None
    for channel in active:
        if channel not in present:
            logging.warning(
                "The omics mask activates %s but %s is absent; the channel takes the training "
                "mean unless supplied by another feature source.",
                OMICS_ORDER[channel], paths[channel],
            )

    n_genes = len(gene_axis)
    tables = {}
    cells: List[str] = []
    for channel, path in present.items():
        aligned, index = _read_omics_table(path, gene_axis)
        tables[channel] = aligned
        cells.extend(cell for cell in index if cell not in cells)

    features: Dict[str, np.ndarray] = {}
    empty_cells: List[str] = []
    for cell in cells:
        matrix = np.full((len(OMICS_ORDER), n_genes), np.nan, dtype=np.float32)
        for channel, aligned in tables.items():
            if cell in aligned.index:
                matrix[channel] = aligned.loc[cell].to_numpy(dtype=np.float32)
        if not np.isfinite(matrix).any():
            empty_cells.append(cell)
            continue
        features[cell] = matrix

    if empty_cells:
        logging.warning(
            "Dropped %d cell line(s) without a single finite value: %s",
            len(empty_cells), ", ".join(empty_cells[:5]),
        )
    if not features:
        raise ValueError(f"The omics tables in {data_dir} hold no cell line with finite values.")
    logging.info(
        "Loaded %d cell lines from %s for channels %s.",
        len(features), data_dir, [OMICS_ORDER[i] for i in sorted(present)],
    )
    return features


def load_gene_axis(data_path: str) -> List[str]:
    """Read the gene order the processed cell features of *data_path* are stored on."""
    axis_path = os.path.join(os.path.dirname(data_path), GENE_AXIS_FILENAME)
    features_path = os.path.join(os.path.dirname(data_path), CELL_FEATURES_FILENAME)

    csv_axis = None
    if os.path.exists(axis_path):
        gene_df = pd.read_csv(axis_path)
        gene_col = gene_df.columns[0]
        csv_axis = [g for g in gene_df[gene_col].astype(str).tolist() if g]

    npz_axis = None
    if os.path.exists(features_path):
        features_npz = np.load(features_path, allow_pickle=True)
        if "__gene_axis__" in features_npz.files:
            npz_axis = [str(g) for g in features_npz["__gene_axis__"].tolist() if str(g)]

    if csv_axis is not None and npz_axis is not None and csv_axis != npz_axis:
        raise ValueError(
            f"{axis_path} lists {len(csv_axis)} genes and {features_path} stores {len(npz_axis)}, "
            "and the two orders differ; the cell features would be read on the wrong gene axis."
        )
    if csv_axis is not None:
        return csv_axis
    if npz_axis is not None:
        return npz_axis
    raise FileNotFoundError(f"No gene axis in {os.path.dirname(data_path)}")


def normalize_cell_features(
    features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    omics_mask: np.ndarray,
) -> np.ndarray:
    """Standardise one cell's omics matrix and zero the channels the mask switches off."""
    filled = np.where(np.isfinite(features), features, mean).astype(np.float32)
    scaled = (filled - mean) / std
    normalized = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return normalized * omics_mask


def collate_fn(batch: list[dict[str, object]]) -> dict[str, object]:
    """Collate batch with string fields handled separately."""
    smiles = [item["smiles"] for item in batch]
    items_without_smiles = [{k: v for k, v in item.items() if k != "smiles"} for item in batch]
    collated = default_collate(items_without_smiles)
    collated["smiles"] = smiles
    return collated


class DrugCellResponseDataset(Dataset):
    """PyTorch Dataset for paired drug-cell response data."""

    def __init__(
        self,
        smiles: np.ndarray,
        cell_features: np.ndarray,
        targets: np.ndarray,
        sample_weights: np.ndarray = None,
        group_ids: np.ndarray = None,
        auxiliary_targets: Optional[Dict[str, np.ndarray]] = None,
        cached_drug_embeddings: Optional[Dict[str, torch.Tensor]] = None,
        pathway_features: Optional[np.ndarray] = None,
        target_aux_features: Optional[np.ndarray] = None,
        cell_indices: Optional[np.ndarray] = None,
    ):
        self.smiles = smiles
        self.cell_indices = cell_indices
        self.cell_features = torch.as_tensor(
            np.asarray(cell_features, dtype=np.float32), dtype=torch.float32
        )
        self.targets = torch.as_tensor(
            np.asarray(targets, dtype=np.float32), dtype=torch.float32
        )
        self.sample_weights = (
            torch.as_tensor(
                np.asarray(sample_weights, dtype=np.float32), dtype=torch.float32
            )
            if sample_weights is not None
            else None
        )
        self.group_ids = (
            torch.as_tensor(
                np.asarray(group_ids, dtype=np.int64), dtype=torch.long
            )
            if group_ids is not None
            else None
        )
        self.auxiliary_targets = {
            str(key): torch.as_tensor(
                np.asarray(value, dtype=np.float32), dtype=torch.float32
            )
            for key, value in (auxiliary_targets or {}).items()
        }
        self.cached_drug_embeddings = cached_drug_embeddings or {}
        self.pathway_features = (
            torch.as_tensor(
                np.asarray(pathway_features, dtype=np.float32),
                dtype=torch.float32,
            )
            if pathway_features is not None
            else None
        )
        self.target_aux_features = (
            torch.as_tensor(
                np.asarray(target_aux_features, dtype=np.float32),
                dtype=torch.float32,
            )
            if target_aux_features is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        smiles = self.smiles[idx]
        if isinstance(smiles, bytes):
            smiles = smiles.decode("utf-8")

        result = {
            "smiles": str(smiles),
            "cell_features": self.cell_features[idx if self.cell_indices is None else self.cell_indices[idx]],
            "response": self.targets[idx],
        }

        if self.sample_weights is not None:
            result["sample_weight"] = self.sample_weights[idx]

        if self.group_ids is not None:
            result["group_id"] = self.group_ids[idx]

        for key, values in self.auxiliary_targets.items():
            result[key] = values[idx]

        if self.pathway_features is not None:
            result["pathway_features"] = self.pathway_features[idx]
        if self.target_aux_features is not None:
            result["target_aux_features"] = self.target_aux_features[idx]

        cached_embedding = self.cached_drug_embeddings.get(str(smiles))
        if cached_embedding is not None:
            if torch.is_tensor(cached_embedding):
                result["drug_embedding"] = cached_embedding.detach().to(
                    dtype=torch.float32
                )
            else:
                result["drug_embedding"] = torch.tensor(
                    cached_embedding, dtype=torch.float32
                )

        return result


class BaseDatasetStrategy(ABC):
    def __init__(
        self,
        data_path,
        evaluation_data_path=None,
        hard_validation=False,
        ood_weighting=True,
        residual_target=False,
        n_splits=1,
        omics_mask: str = "1,1,1,1",
        use_pathway_target_features: bool = False,
        split_order: str = "shuffle",
        training_mode: str = "standard",
        cell_features_override: Optional[Dict[str, np.ndarray]] = None,
        cell_feature_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ):
        """Initialize base dataset strategy state."""
        training_mode = str(training_mode or "standard").lower()
        if training_mode not in TRAINING_MODES:
            raise ValueError(
                f"training_mode must be one of {sorted(TRAINING_MODES)}, got: {training_mode!r}"
            )
        self.training_mode = training_mode
        self.data_path = data_path
        self.evaluation_data_path = evaluation_data_path
        self.n_splits = max(1, int(n_splits))
        split_order = str(split_order or "shuffle").lower()
        if split_order not in {"shuffle", "canonical"}:
            raise ValueError(
                "split_order must be one of {'shuffle', 'canonical'}, "
                f"got: {split_order!r}"
            )
        self.split_order = split_order
        self.hard_validation = hard_validation
        self.ood_weighting = ood_weighting
        self.residual_target = residual_target
        self._fingerprint_cache: dict = {}
        self._kgram_cache: dict = {}
        self._omics_mask = np.array(
            parse_omics_mask(omics_mask), dtype=np.float32
        ).reshape(len(OMICS_ORDER), 1)
        self.use_pathway_target_features = bool(use_pathway_target_features)
        self._pathway_target_cache: Optional[Dict[str, object]] = None
        self.cell_features_override = cell_features_override
        self._external_cell_feature_stats = cell_feature_stats
        self.cell_feature_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None

    @property
    def has_validation_split(self) -> bool:
        """Return whether this training mode holds out a validation set."""
        return self.training_mode != "full"

    @property
    def has_test_split(self) -> bool:
        """Return whether this training mode holds out a test set."""
        return self.training_mode == "standard"

    def _drop_last_training_batch(
        self, n_samples: int, batch_size: int, is_training: bool
    ) -> bool:
        """Decide whether a partial training batch is dropped, keeping every sample in full mode."""
        if not is_training or n_samples <= batch_size:
            return False
        if self.training_mode != "full":
            return True
        remainder = n_samples % batch_size
        if remainder == 1:
            logging.warning(
                "Full training mode drops 1 of %d samples per epoch: a final batch of one row "
                "cannot pass the cell encoder's batch normalization. Change --batch_size to keep "
                "it.",
                n_samples,
            )
            return True
        return False

    def _empty_like(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a zero-row frame with the same columns, standing in for an omitted split."""
        return frame.iloc[:0].copy()

    def _full_training_split(self, dataset_df: pd.DataFrame) -> Tuple[pd.DataFrame, ...]:
        """Return every eligible row as the training split, without validation or test data."""
        dataset_df = self._with_drug_identity(dataset_df)
        x_train = self._select_model_inputs(dataset_df)
        y_train = dataset_df[["pic50"]]
        logging.info(
            "Full training mode: %d samples, %d drug identities, %d cell lines, no held-out data.",
            len(x_train),
            int(dataset_df["drug_identity"].nunique()),
            int(dataset_df["cell_line_name"].nunique()),
        )
        self._validate_r2_prerequisites(y_train, None, None)
        x_empty = self._empty_like(x_train)
        y_empty = self._empty_like(y_train)
        return x_train, x_empty, x_empty.copy(), y_train, y_empty, y_empty.copy()

    def _select_model_inputs(self, dataset_df: pd.DataFrame) -> pd.DataFrame:
        """Select model input columns for DataLoader construction."""
        keep = ["drug_name", "cell_line_name"]
        if "drug_id" in dataset_df.columns:
            keep.append("drug_id")
        return dataset_df[keep].copy()

    def _build_xy_triplet(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, ...]:
        x_train = self._select_model_inputs(train_df)
        y_train = train_df[["pic50"]]
        x_val = self._select_model_inputs(val_df)
        y_val = val_df[["pic50"]]
        x_test = self._select_model_inputs(test_df)
        y_test = test_df[["pic50"]]
        return x_train, x_val, x_test, y_train, y_val, y_test

    def _load_pathway_target_features(
        self, data_path: str
    ) -> Optional[Dict[str, object]]:
        """Lazy-load pathway/target features npz. Returns None if disabled or absent."""
        if not self.use_pathway_target_features:
            return None
        if self._pathway_target_cache is not None:
            return self._pathway_target_cache

        npz_path = os.path.join(
            os.path.dirname(data_path), PATHWAY_TARGET_FEATURES_FILENAME
        )
        if not os.path.exists(npz_path):
            logging.warning(
                "Pathway/target features requested but file not found: %s. "
                "Continuing without them.",
                npz_path,
            )
            self.use_pathway_target_features = False
            return None

        npz = np.load(npz_path, allow_pickle=True)
        pathway_by_drug_id: Dict[int, np.ndarray] = {}
        target_by_drug_id: Dict[int, np.ndarray] = {}
        for key in npz.files:
            if key.startswith("pathway::"):
                drug_id_int = int(key.split("::", 1)[1])
                pathway_by_drug_id[drug_id_int] = np.asarray(
                    npz[key], dtype=np.float32
                )
            elif key.startswith("target::"):
                drug_id_int = int(key.split("::", 1)[1])
                target_by_drug_id[drug_id_int] = np.asarray(
                    npz[key], dtype=np.float32
                )
        pathway_vocab = (
            [str(name) for name in npz["__pathway_vocab__"].tolist()]
            if "__pathway_vocab__" in npz.files
            else []
        )
        target_vocab = (
            [str(name) for name in npz["__target_vocab__"].tolist()]
            if "__target_vocab__" in npz.files
            else []
        )

        pathway_dim = (
            len(next(iter(pathway_by_drug_id.values())))
            if pathway_by_drug_id
            else len(pathway_vocab)
        )
        target_dim = (
            len(next(iter(target_by_drug_id.values())))
            if target_by_drug_id
            else len(target_vocab)
        )

        self._pathway_target_cache = {
            "pathway_by_drug_id": pathway_by_drug_id,
            "target_by_drug_id": target_by_drug_id,
            "pathway_vocab": pathway_vocab,
            "target_vocab": target_vocab,
            "pathway_dim": int(pathway_dim),
            "target_dim": int(target_dim),
        }
        logging.info(
            "Loaded pathway/target features from %s: %d drugs, pathway_dim=%d, "
            "target_dim=%d.",
            npz_path,
            len(pathway_by_drug_id),
            int(pathway_dim),
            int(target_dim),
        )
        return self._pathway_target_cache

    def _lookup_pathway_target_arrays(
        self,
        drug_ids: pd.Series,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Resolve per-row pathway/target arrays from drug_id."""
        if not self.use_pathway_target_features or self._pathway_target_cache is None:
            return None, None
        cache = self._pathway_target_cache
        pathway_dim = int(cache["pathway_dim"])
        target_dim = int(cache["target_dim"])
        pathway_lookup = cache["pathway_by_drug_id"]
        target_lookup = cache["target_by_drug_id"]
        zero_pathway = np.zeros(pathway_dim, dtype=np.float32)
        zero_target = np.zeros(target_dim, dtype=np.float32)

        drug_id_ints = pd.to_numeric(drug_ids, errors="coerce").to_numpy()
        pathway_rows = np.empty((drug_id_ints.shape[0], pathway_dim), dtype=np.float32)
        target_rows = np.empty((drug_id_ints.shape[0], target_dim), dtype=np.float32)
        missing = 0
        for idx, drug_id in enumerate(drug_id_ints):
            if np.isnan(drug_id):
                pathway_rows[idx] = zero_pathway
                target_rows[idx] = zero_target
                missing += 1
                continue
            key = int(drug_id)
            pathway_rows[idx] = pathway_lookup.get(key, zero_pathway)
            target_rows[idx] = target_lookup.get(key, zero_target)
            if key not in pathway_lookup:
                missing += 1
        if missing:
            logging.warning(
                "Pathway/target lookup: %d/%d rows had no drug entry; using zeros.",
                missing,
                drug_id_ints.shape[0],
            )
        return pathway_rows, target_rows

    def _attach_cell_features(self, dataset_df: pd.DataFrame, base_dir: str) -> pd.DataFrame:
        if self.cell_features_override is not None:
            return self._attach_override_cell_features(dataset_df)
        features_path = os.path.join(base_dir, CELL_FEATURES_FILENAME)
        features_npz = np.load(features_path, allow_pickle=True)
        features_lookup = {
            key: features_npz[key]
            for key in features_npz.files
            if not key.startswith("__")
        }

        dataset_df = dataset_df.copy()
        dataset_df["cell_line_features"] = dataset_df["cell_line_name"].map(
            features_lookup
        )
        return dataset_df

    def _attach_override_cell_features(self, dataset_df: pd.DataFrame) -> pd.DataFrame:
        """Attach caller-supplied cell features and drop rows without any."""
        dataset_df = dataset_df.copy()
        dataset_df["cell_line_name"] = dataset_df["cell_line_name"].astype(str)
        dataset_df["cell_line_features"] = dataset_df["cell_line_name"].map(
            self.cell_features_override
        )
        known = dataset_df["cell_line_features"].notna()
        if not known.all():
            missing_cells = sorted(set(dataset_df.loc[~known, "cell_line_name"]))
            logging.warning(
                "Dropped %d of %d response rows for %d cell line(s) without features: %s",
                int((~known).sum()),
                len(dataset_df),
                len(missing_cells),
                ", ".join(missing_cells[:5]),
            )
            dataset_df = dataset_df[known].reset_index(drop=True)
        if dataset_df.empty:
            raise ValueError(
                "No response row is left after matching cell lines to the supplied features."
            )
        return dataset_df

    def _read_dataset(self, path: str) -> pd.DataFrame:
        dataset_df = pd.read_csv(path)
        required = {"drug_name", "smiles", "cell_line_name", "pic50"}
        missing = required.difference(dataset_df.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for column in ("drug_name", "smiles", "cell_line_name"):
            if dataset_df[column].fillna("").astype(str).str.strip().eq("").any():
                raise ValueError(f"{path} contains a missing or empty {column}.")
        if not np.isfinite(pd.to_numeric(dataset_df["pic50"], errors="coerce")).all():
            raise ValueError(f"{path} contains a missing or non-finite pic50 value.")
        identities = self._get_drug_identity_series(dataset_df)
        counts = identities.groupby(dataset_df["drug_name"]).nunique()
        conflicts = counts[counts > 1].index.tolist()
        if conflicts:
            raise ValueError(f"{path} maps drug names to multiple structures: {conflicts[:5]}")
        if "cell_line_features" not in dataset_df.columns:
            dataset_df = self._attach_cell_features(dataset_df, os.path.dirname(path))
        if dataset_df.empty:
            raise ValueError(f"Dataset is empty after loading: {path}")
        return dataset_df

    def read_and_shuffle_dataset(
        self, random_state: Optional[int]
    ) -> Dict[str, Optional[pd.DataFrame]]:
        """Read and shuffle the main dataset."""
        try:
            dataset_raw = self._read_dataset(self.data_path)
        except FileNotFoundError:
            logging.error("Dataset file not found at: %s", self.data_path)
            raise

        if self.split_order == "canonical":
            dataset_raw = dataset_raw.sort_values(
                ["cell_line_name", "drug_id"], kind="mergesort"
            ).reset_index(drop=True)
            logging.info(
                "Dataset loaded with %d samples (canonical split order).",
                len(dataset_raw),
            )
        else:
            dataset_raw = dataset_raw.sample(
                frac=1, random_state=random_state
            ).reset_index(drop=True)
            logging.info("Dataset loaded with %d samples.", len(dataset_raw))
        self._load_pathway_target_features(self.data_path)
        return {"dataset": dataset_raw, "evaluation_dataset": None}

    @staticmethod
    def _map_feature_lookup(
        cell_features_lookup: Union[pd.Series, Dict[str, np.ndarray]],
        transform: Callable[[np.ndarray], np.ndarray],
    ) -> Union[pd.Series, Dict[str, np.ndarray]]:
        if hasattr(cell_features_lookup, "apply"):
            return cell_features_lookup.apply(transform)
        if isinstance(cell_features_lookup, dict):
            return {key: transform(value) for key, value in cell_features_lookup.items()}
        raise TypeError(
            f"Unsupported cell feature lookup type: {type(cell_features_lookup).__name__}"
        )

    def _align_cell_feature_lookup(
        self, cell_features_lookup, source_axis, target_axis
    ):
        index_map = {gene: i for i, gene in enumerate(source_axis)}
        indices = [index_map[gene] for gene in target_axis if gene in index_map]
        if not indices:
            raise ValueError(
                "Gene axis intersection is empty; cannot align cell features."
            )

        def transform(arr):
            if not isinstance(arr, np.ndarray):
                return arr
            if arr.ndim != 2:
                raise ValueError(
                    f"Cell feature array must be 2D, got shape {arr.shape}."
                )
            if arr.shape[0] == len(source_axis):
                return arr[indices, :]
            if arr.shape[1] == len(source_axis):
                return arr[:, indices]
            raise ValueError(
                f"Cell feature axis length mismatch for shape {arr.shape}; expected one dimension to equal "
                f"{len(source_axis)}."
            )

        return self._map_feature_lookup(cell_features_lookup, transform)

    @staticmethod
    @lru_cache(maxsize=4096)
    def _normalize_smiles_for_identity(smiles_value: object) -> str:
        text = str(smiles_value).strip()
        mol = Chem.MolFromSmiles(text)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid SMILES in response data: {smiles_value!r}")
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

    def _get_drug_identity_series(self, dataset_df: pd.DataFrame) -> pd.Series:
        if "smiles" not in dataset_df.columns:
            return dataset_df["drug_name"].astype(str)
        smiles = dataset_df["smiles"]
        identities = {value: self._normalize_smiles_for_identity(value) for value in smiles.unique()}
        return smiles.map(identities)

    def _with_drug_identity(self, dataset_df: pd.DataFrame) -> pd.DataFrame:
        out_df = dataset_df.copy()
        out_df["drug_identity"] = self._get_drug_identity_series(out_df)
        return out_df

    def _pair_group_series(self, dataset_df: pd.DataFrame) -> pd.Series:
        with_identity = self._with_drug_identity(dataset_df)
        return (
            with_identity["drug_identity"].astype(str)
            + "||"
            + with_identity["cell_line_name"].astype(str)
        )

    @staticmethod
    def _smiles_kgram_tokens(smiles: object, k: int = 3) -> set[str]:
        if smiles is None:
            return set()
        text = BaseDatasetStrategy._normalize_smiles_for_identity(smiles)
        if len(text) <= k:
            return {text}
        return {text[idx : idx + k] for idx in range(len(text) - k + 1)}

    def _build_identity_smiles_lookup(self, dataset_df: pd.DataFrame) -> Dict[str, str]:
        if "smiles" not in dataset_df.columns:
            return {}
        return {key: key for key in self._get_drug_identity_series(dataset_df).unique()}

    def _compute_identity_hardness_scores(
        self,
        dataset_df: pd.DataFrame,
        candidate_identities: List[str],
        reference_identities: List[str],
    ) -> Dict[str, float]:
        candidate_ids = [str(identity) for identity in candidate_identities]
        reference_ids = [str(identity) for identity in reference_identities]
        if not candidate_ids:
            return {}

        smiles_lookup = self._build_identity_smiles_lookup(dataset_df)
        if not smiles_lookup:
            logging.warning(
                "SMILES lookup unavailable while computing identity hardness; using zero hardness scores."
            )
            return {identity: 0.0 for identity in candidate_ids}

        all_ids = sorted(set(candidate_ids) | set(reference_ids))
        fp_lookup = {}
        for identity in all_ids:
            if identity in self._fingerprint_cache:
                fp_lookup[identity] = self._fingerprint_cache[identity]
                continue
            smiles = smiles_lookup.get(identity)
            if not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            self._fingerprint_cache[identity] = fp
            fp_lookup[identity] = fp

        token_lookup = {}
        for identity in all_ids:
            if identity not in self._kgram_cache:
                self._kgram_cache[identity] = self._smiles_kgram_tokens(
                    smiles_lookup.get(identity), k=3
                )
            token_lookup[identity] = self._kgram_cache[identity]

        ref_fp_ids = [ref_id for ref_id in reference_ids if ref_id in fp_lookup]
        ref_fps = [fp_lookup[ref_id] for ref_id in ref_fp_ids]

        hardness_scores = {}
        for candidate in candidate_ids:
            ref_pool = [ref_id for ref_id in reference_ids if ref_id != candidate]
            if not ref_pool:
                hardness_scores[candidate] = 0.0
                continue

            similarities: list[float] = []
            if candidate in fp_lookup:
                cand_fp = fp_lookup[candidate]
                bulk_sims = DataStructs.BulkTanimotoSimilarity(cand_fp, ref_fps)
                similarities = [
                    float(sim)
                    for ref_id, sim in zip(ref_fp_ids, bulk_sims)
                    if ref_id != candidate
                ]

            if not similarities:
                cand_tokens = token_lookup.get(candidate, set())
                if cand_tokens:
                    for ref_id in ref_pool:
                        ref_tokens = token_lookup.get(ref_id, set())
                        if not ref_tokens:
                            continue
                        union_size = len(cand_tokens | ref_tokens)
                        if union_size == 0:
                            continue
                        similarities.append(len(cand_tokens & ref_tokens) / union_size)

            max_similarity = max(similarities) if similarities else 0.0
            hardness_scores[candidate] = float(np.clip(1.0 - max_similarity, 0.0, 1.0))

        return hardness_scores

    def _select_hard_validation_identities(
        self,
        dataset_df: pd.DataFrame,
        train_val_identities: list[str],
        requested_val_count: int,
        target_val_rows: int,
        rng: np.random.Generator,
    ) -> tuple[set[str], set[str], int, Dict[str, float]]:
        """Select hard validation identities."""
        normalized_identities = [str(identity) for identity in train_val_identities]
        if len(normalized_identities) < 2:
            raise ValueError(
                "Train/validation identity pool must contain at least 2 identities."
            )

        seed_val_count = min(
            max(1, int(requested_val_count)),
            len(normalized_identities) - 1,
        )
        shuffled_ids = rng.permutation(normalized_identities)
        seed_train_ids = set(shuffled_ids[seed_val_count:])

        hardness_scores = self._compute_identity_hardness_scores(
            dataset_df,
            normalized_identities,
            list(seed_train_ids),
        )
        identity_row_counts = (
            dataset_df["drug_identity"].astype(str).value_counts().to_dict()
        )
        ranked_ids = sorted(
            normalized_identities,
            key=lambda identity: (
                hardness_scores.get(identity, 0.0),
                rng.random(),
            ),
            reverse=True,
        )

        val_identities: set[str] = set()
        val_rows = 0
        for identity in ranked_ids:
            if len(normalized_identities) - len(val_identities) <= 1:
                break
            val_identities.add(identity)
            val_rows += int(identity_row_counts.get(identity, 0))
            if val_rows >= target_val_rows and len(val_identities) >= seed_val_count:
                break

        train_identities = set(normalized_identities) - val_identities
        return train_identities, val_identities, val_rows, hardness_scores

    def _encode_cell_identities(
        self,
        dataset_df: pd.DataFrame,
        x_train: pd.DataFrame,
        x_val: pd.DataFrame,
        x_test: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode cell_line_name values as integer IDs."""
        all_cells = pd.Index(dataset_df["cell_line_name"].astype(str).unique())
        cell_to_id = {cell_name: idx for idx, cell_name in enumerate(all_cells)}

        def encode(split_df: pd.DataFrame) -> np.ndarray:
            encoded = split_df["cell_line_name"].astype(str).map(cell_to_id)
            if encoded.isna().any():
                raise ValueError("Found cell lines not present in dataset cell index.")
            return encoded.to_numpy(dtype=np.int32)

        return encode(x_train), encode(x_val), encode(x_test)

    def _compute_train_sample_weights(
        self,
        train_df: pd.DataFrame,
        rare_alpha: float = 0.5,
        ood_beta: float = 0.5,
        clip_min: float = 0.5,
        clip_max: float = 3.0,
    ) -> Optional[np.ndarray]:
        if not self.ood_weighting:
            return None

        with_identity = self._with_drug_identity(train_df)
        if with_identity.empty:
            return None

        counts = with_identity["drug_identity"].value_counts().astype(float)
        if counts.empty:
            return None

        median_count = float(np.median(counts.values))
        median_count = max(median_count, 1.0)

        rare_factor = (
            with_identity["drug_identity"]
            .map(
                lambda identity: (median_count / max(float(counts.loc[identity]), 1.0))
                ** rare_alpha
            )
            .astype(float)
            .to_numpy()
        )

        identities = counts.index.astype(str).tolist()
        hardness = self._compute_identity_hardness_scores(
            with_identity, identities, identities
        )
        hardness_values = np.array(
            [hardness.get(identity, 0.0) for identity in identities], dtype=np.float32
        )
        if hardness_values.size > 0 and float(np.ptp(hardness_values)) > 1e-8:
            hardness_norm = (hardness_values - hardness_values.min()) / np.ptp(
                hardness_values
            )
        else:
            hardness_norm = np.zeros_like(hardness_values)
        ood_factor_by_identity = {
            identity: 1.0 + (ood_beta * float(hardness_score))
            for identity, hardness_score in zip(identities, hardness_norm)
        }
        ood_factor = (
            with_identity["drug_identity"]
            .astype(str)
            .map(ood_factor_by_identity)
            .astype(float)
            .to_numpy()
        )

        sample_weights = rare_factor * ood_factor
        finite_mask = np.isfinite(sample_weights) & (sample_weights > 0)
        if not finite_mask.any():
            logging.warning(
                "Computed invalid sample weights; falling back to uniform weights."
            )
            return np.ones(len(with_identity), dtype=np.float32)

        mean_weight = float(sample_weights[finite_mask].mean())
        if mean_weight <= 0:
            mean_weight = 1.0
        sample_weights = sample_weights / mean_weight
        if not finite_mask.all():
            logging.warning(
                "%d of %d sample weights were invalid; using the neutral weight 1.0 for them.",
                int((~finite_mask).sum()),
                int(finite_mask.size),
            )
            sample_weights = np.where(finite_mask, sample_weights, 1.0)
        sample_weights = np.clip(sample_weights, clip_min, clip_max).astype(np.float32)

        logging.info(
            "Applied rare/OOD weighting on training data: identities=%d, alpha=%.2f, beta=%.2f, "
            "mean=%.3f, min=%.3f, max=%.3f",
            len(identities),
            rare_alpha,
            ood_beta,
            float(sample_weights.mean()),
            float(sample_weights.min()),
            float(sample_weights.max()),
        )
        return sample_weights

    def _apply_global_mean_residual_targets(
        self,
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    ):
        """Build residual targets using the training-set global mean."""
        target_col = y_train.columns[0]

        y_train_numeric = pd.to_numeric(
            y_train[target_col], errors="coerce"
        ).reset_index(drop=True)
        if y_train_numeric.isna().all():
            raise ValueError(
                "Residual target cannot be computed: all training targets are NaN."
            )

        target_mean = float(y_train_numeric.mean())

        def _residual_frame(y_df):
            y_numeric = (
                pd.to_numeric(y_df[target_col], errors="coerce")
                .fillna(target_mean)
                .to_numpy(dtype=np.float32)
            )
            y_res = y_df.copy()
            y_res[target_col] = y_numeric - target_mean
            return y_res

        y_train_residual = _residual_frame(y_train)
        y_val_residual = _residual_frame(y_val)
        y_test_residual = _residual_frame(y_test)

        logging.info(
            "Residual target enabled: global_train_mean=%.4f",
            target_mean,
        )

        residual_metadata = {
            "residual_target": True,
            "target_transform": "residual",
            "target_mean": target_mean,
            "fallback_global_mean": target_mean,
        }
        return y_train_residual, y_val_residual, y_test_residual, residual_metadata

    def _maybe_apply_target_transform(
        self,
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    ):
        """Apply the residual target transform when enabled and return metadata."""
        if self.residual_target:
            return self._apply_global_mean_residual_targets(
                x_train,
                y_train,
                x_val,
                y_val,
                x_test,
                y_test,
            )
        return y_train, y_val, y_test, {"target_transform": "none"}

    def _build_additive_auxiliary_targets(
        self,
        x_train: pd.DataFrame,
        y_train: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        """Build train-fold auxiliary targets in current target space."""
        target_col = y_train.columns[0]
        x_train_reset = self._with_drug_identity(x_train.reset_index(drop=True))
        x_train_reset["cell_line_name"] = x_train_reset["cell_line_name"].astype(str)
        x_train_reset["drug_identity"] = x_train_reset["drug_identity"].astype(str)
        y_numeric = pd.to_numeric(
            y_train[target_col], errors="coerce"
        ).reset_index(drop=True)
        global_mean = float(y_numeric.mean())
        if not np.isfinite(global_mean):
            raise ValueError("Cannot build additive auxiliary targets: train mean is non-finite.")

        y_filled = y_numeric.fillna(global_mean)
        train_with_target = x_train_reset.assign(_target=y_filled)
        drug_means = train_with_target.groupby("drug_identity")["_target"].mean()
        cell_means = train_with_target.groupby("cell_line_name")["_target"].mean()
        cell_baseline = (
            x_train_reset["cell_line_name"].map(cell_means).fillna(global_mean)
        )
        drug_marginal_residual = y_filled - cell_baseline
        drug_marginal_means = (
            x_train_reset.assign(_drug_marginal_residual=drug_marginal_residual)
            .groupby("drug_identity")["_drug_marginal_residual"]
            .mean()
        )

        aux = pd.DataFrame(index=x_train_reset.index)
        aux["drug_marginal_target"] = (
            x_train_reset["drug_identity"].map(drug_marginal_means).fillna(0.0)
        )
        aux["cell_effect_target"] = (
            x_train_reset["cell_line_name"].map(cell_means).fillna(global_mean)
            - global_mean
        )
        metadata = {
            "additive_global_mean": global_mean,
            "additive_train_drugs": float(len(drug_means)),
            "additive_train_cells": float(len(cell_means)),
        }
        logging.info(
            "Auxiliary targets prepared: global_mean=%.4f drugs=%d cells=%d",
            global_mean,
            len(drug_means),
            len(cell_means),
        )
        return aux.astype(np.float32), metadata

    def _validate_r2_prerequisites(
        self,
        y_train: pd.DataFrame,
        y_val: Optional[pd.DataFrame],
        y_test: Optional[pd.DataFrame],
    ) -> None:
        """Validate target distributions for R2 computation, skipping splits the mode omits."""
        datasets = [("Training", y_train), ("Validation", y_val), ("Test", y_test)]

        for name, y_data in datasets:
            if y_data is None:
                continue
            y_values = y_data["pic50"].values

            if len(y_values) < 2:
                raise ValueError(f"{name} set has < 2 samples: cannot calculate R2")

            if np.var(y_values) == 0:
                logging.warning("%s set has zero variance in targets", name)

            if np.isnan(y_values).any():
                raise ValueError(f"{name} set contains NaN values")

            logging.debug(
                "%s set: %d samples, mean=%.3f, std=%.3f, range=[%.3f, %.3f]",
                name,
                len(y_values),
                float(np.mean(y_values)),
                float(np.std(y_values)),
                float(np.min(y_values)),
                float(np.max(y_values)),
            )

    def _stack_cell_features(
        self,
        cell_features_lookup: Union[pd.Series, Dict[str, np.ndarray]],
        cell_line_names: Optional[List[str]] = None,
    ) -> np.ndarray:
        if hasattr(cell_features_lookup, "loc"):
            if cell_line_names is None:
                selected = cell_features_lookup
            else:
                name_index = pd.Index(cell_line_names)
                selected = cell_features_lookup.loc[
                    cell_features_lookup.index.intersection(name_index)
                ]
            arrays = [arr for arr in selected.values if isinstance(arr, np.ndarray)]
        elif isinstance(cell_features_lookup, dict):
            if cell_line_names is None:
                values = cell_features_lookup.values()
            else:
                selected_keys = pd.Index(cell_line_names).intersection(
                    pd.Index(cell_features_lookup.keys())
                )
                values = [cell_features_lookup[key] for key in selected_keys]
            arrays = [arr for arr in values if isinstance(arr, np.ndarray)]
        else:
            raise TypeError(
                f"Unsupported cell feature lookup type: {type(cell_features_lookup).__name__}"
            )
        if not arrays:
            raise ValueError("No cell line features available for normalization.")
        return np.stack(arrays, axis=0)

    def _compute_cell_feature_stats(
        self,
        cell_features_lookup: Union[pd.Series, Dict[str, np.ndarray]],
        cell_line_names: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._external_cell_feature_stats is not None:
            return self._validated_external_cell_feature_stats(cell_features_lookup)

        stacked = self._stack_cell_features(
            cell_features_lookup, cell_line_names
        ).astype(np.float32, copy=False)

        channel_has_data = (stacked != 0.0).any(axis=2, keepdims=True)
        valid_mask = np.isfinite(stacked) & channel_has_data
        valid_count = valid_mask.sum(axis=0).astype(np.float32)

        safe_values = np.where(valid_mask, stacked, 0.0).astype(np.float32, copy=False)
        sum_values = safe_values.sum(axis=0, dtype=np.float64)
        mean = np.divide(
            sum_values,
            valid_count,
            out=np.zeros_like(sum_values, dtype=np.float64),
            where=valid_count > 0,
        )

        centered = np.where(valid_mask, stacked - mean, 0.0).astype(
            np.float32, copy=False
        )
        sq_sum = np.square(centered, dtype=np.float64).sum(axis=0, dtype=np.float64)
        variance = np.divide(
            sq_sum,
            valid_count,
            out=np.zeros_like(sq_sum, dtype=np.float64),
            where=valid_count > 0,
        )
        variance = np.clip(variance, a_min=0.0, a_max=None)
        std = np.sqrt(variance)

        mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        std = np.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0).astype(
            np.float32, copy=False
        )
        mean[valid_count == 0] = 0.0
        std[(valid_count <= 1) | (std < 1e-6)] = 1.0
        self.cell_feature_stats = (mean, std)
        return mean, std

    def _validated_external_cell_feature_stats(
        self,
        cell_features_lookup: Union[pd.Series, Dict[str, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the caller's cell feature statistics after checking they fit the data."""
        mean, std = self._external_cell_feature_stats
        mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float32)
        values = (
            cell_features_lookup.values()
            if isinstance(cell_features_lookup, dict)
            else list(cell_features_lookup)
        )
        sample = next(
            (arr for arr in values if isinstance(arr, np.ndarray) and arr.ndim == 2), None
        )
        if sample is not None and sample.shape != mean.shape:
            raise ValueError(
                f"The supplied cell feature statistics have shape {mean.shape}, but the data's "
                f"cell features have shape {sample.shape}."
            )
        self.cell_feature_stats = (mean, std)
        return mean, std

    def _apply_cell_feature_transform(
        self,
        cell_features_lookup: Union[pd.Series, Dict[str, np.ndarray]],
        mean: np.ndarray,
        std: np.ndarray,
    ) -> Union[pd.Series, Dict[str, np.ndarray]]:
        mask = self._omics_mask

        def transform(arr):
            if not isinstance(arr, np.ndarray):
                return arr
            return normalize_cell_features(arr, mean, std, mask)

        return self._map_feature_lookup(cell_features_lookup, transform)

    @staticmethod
    def _relative_val_size_for_kfold(n_splits: int) -> float:
        outer_test_ratio = 1.0 / float(max(2, n_splits))
        relative = VALIDATION_SPLIT_RATIO / max(1e-6, 1.0 - outer_test_ratio)
        return float(min(max(relative, 1e-3), 0.5))

    @staticmethod
    def _fold_seed(random_state: Optional[int], fold_idx: int) -> Optional[int]:
        if random_state is None:
            return None
        return int(random_state) + int(fold_idx)

    @staticmethod
    def _clone_cell_feature_lookup(
        cell_features_lookup: Union[pd.Series, Dict[str, np.ndarray]],
    ) -> Union[pd.Series, Dict[str, np.ndarray]]:
        if hasattr(cell_features_lookup, "apply"):
            return cell_features_lookup.apply(
                lambda value: (
                    np.array(value, copy=True)
                    if isinstance(value, np.ndarray)
                    else np.asarray(value).copy()
                )
            )
        return {
            key: (
                np.array(value, copy=True)
                if isinstance(value, np.ndarray)
                else np.asarray(value).copy()
            )
            for key, value in cell_features_lookup.items()
        }

    @abstractmethod
    def split_dataset(self, dataset, *args, **kwargs): ...

    @abstractmethod
    def prepare_dataset(self, dataset_dict, split_type, batch_size, random_state): ...

    def _filter_cells_by_active_mask(self, dataset_df: pd.DataFrame) -> pd.DataFrame:
        """Drop cell lines with no finite non-zero signal in the active omics channels."""
        active = [i for i, v in enumerate(self._omics_mask.flatten()) if v > 0]
        if len(active) == 4:
            return dataset_df

        def _channel_has_signal(arr: np.ndarray, channel_idx: int) -> bool:
            channel = arr[channel_idx]
            finite = np.isfinite(channel)
            return bool(np.any(finite & (channel != 0.0)))

        def has_signal(arr: np.ndarray) -> bool:
            if not isinstance(arr, np.ndarray) or arr.ndim != 2:
                return True
            if arr.shape[0] != int(self._omics_mask.shape[0]):
                return True
            return any(_channel_has_signal(arr, ch) for ch in active)

        unique = (
            dataset_df[["cell_line_name", "cell_line_features"]]
            .drop_duplicates("cell_line_name")
        )
        signal_mask = unique["cell_line_features"].apply(has_signal)
        valid_cells = set(unique.loc[signal_mask, "cell_line_name"])

        n_cells_before = dataset_df["cell_line_name"].nunique()
        filtered = dataset_df[dataset_df["cell_line_name"].isin(valid_cells)].reset_index(drop=True)
        n_removed = n_cells_before - len(valid_cells)
        if n_removed > 0:
            logging.info(
                "Ablation filter (active_channels=%s): removed %d cell lines with no signal "
                "in active omics (%d -> %d rows).",
                active,
                n_removed,
                len(dataset_df),
                len(filtered),
            )
        return filtered

    def create_drug_cell_dataset(
        self, dataset_raw: pd.DataFrame
    ) -> Tuple[pd.Series, pd.Series]:
        drug_smiles_lookup = (
            dataset_raw[["drug_name", "smiles"]]
            .drop_duplicates(subset="drug_name")
            .set_index("drug_name")["smiles"]
        )

        cell_features_lookup = (
            dataset_raw[["cell_line_name", "cell_line_features"]]
            .drop_duplicates(subset="cell_line_name")
            .set_index("cell_line_name")["cell_line_features"]
        )
        return drug_smiles_lookup, cell_features_lookup

    def create_data_loader(
        self,
        x_data_df: pd.DataFrame,
        y_data_df: pd.DataFrame,
        batch_size: int,
        cell_features_lookup: Union[pd.Series, Dict[str, np.ndarray]],
        drug_smiles_lookup: pd.Series,
        is_training: bool = True,
        sample_weights: Optional[np.ndarray] = None,
        group_ids: Optional[np.ndarray] = None,
        auxiliary_targets: Optional[pd.DataFrame] = None,
        return_filtered_data: bool = False,
        original_y_data_df: Optional[pd.DataFrame] = None,
        num_workers: int = DEFAULT_NUM_WORKERS,
    ) -> (
        Tuple[Tuple[()], Tuple[int, ...], DataLoader]
        | Tuple[Tuple[()], Tuple[int, ...], DataLoader, pd.DataFrame, pd.DataFrame]
    ):
        """Create DataLoader from prepared split inputs."""
        logging.info(
            "Creating DataLoader. Training: %s, Samples: %d",
            is_training,
            len(x_data_df),
        )

        if len(x_data_df) != len(y_data_df):
            raise ValueError(
                f"Mismatch in lengths of x_data_df ({len(x_data_df)}) and y_data_df ({len(y_data_df)})."
            )

        def _reset_as_dataframe(values, default_col_name="target"):
            if isinstance(values, pd.DataFrame):
                return values.reset_index(drop=True)
            if isinstance(values, pd.Series):
                col_name = values.name if values.name else default_col_name
                return values.reset_index(drop=True).to_frame(name=col_name)

            arr = np.asarray(values)
            if arr.ndim == 0:
                arr = np.expand_dims(arr, axis=0)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            return pd.DataFrame(arr)

        x_data_df_reset = x_data_df.reset_index(drop=True)
        y_data_df_reset = _reset_as_dataframe(y_data_df, default_col_name="pic50")
        input_rows = len(x_data_df_reset)

        def _optional_aligned_series(values, field_name):
            if values is None:
                return None
            values_arr = np.asarray(values).reshape(-1)
            if len(values_arr) != len(x_data_df_reset):
                raise ValueError(
                    f"Mismatch in lengths of x_data_df ({len(x_data_df_reset)}) and {field_name} ({len(values_arr)})."
                )
            return pd.Series(values_arr)

        sample_weights_series = _optional_aligned_series(
            sample_weights, "sample_weights"
        )
        group_ids_series = _optional_aligned_series(group_ids, "group_ids")
        auxiliary_targets_reset = None
        if auxiliary_targets is not None:
            auxiliary_targets_reset = auxiliary_targets.reset_index(drop=True)
            if len(auxiliary_targets_reset) != len(x_data_df_reset):
                raise ValueError(
                    "Mismatch in lengths of x_data_df "
                    f"({len(x_data_df_reset)}) and auxiliary_targets "
                    f"({len(auxiliary_targets_reset)})."
                )

        valid_indices = x_data_df_reset["cell_line_name"].isin(
            cell_features_lookup.index
        ) & x_data_df_reset["drug_name"].isin(drug_smiles_lookup.index)

        x_data_filtered = x_data_df_reset[valid_indices].reset_index(drop=True)
        y_data_filtered = y_data_df_reset[valid_indices].reset_index(drop=True)
        sample_weights_filtered = (
            sample_weights_series[valid_indices].to_numpy(dtype=np.float32)
            if sample_weights_series is not None
            else None
        )
        group_ids_filtered = (
            group_ids_series[valid_indices].to_numpy(dtype=np.int32)
            if group_ids_series is not None
            else None
        )
        auxiliary_targets_filtered = None
        if auxiliary_targets_reset is not None:
            aux_filtered = auxiliary_targets_reset[valid_indices].reset_index(drop=True)
            auxiliary_targets_filtered = {
                col: aux_filtered[col].to_numpy(dtype=np.float32).reshape(-1, 1)
                for col in aux_filtered.columns
            }

        filtered_out = input_rows - len(x_data_filtered)
        if filtered_out > 0:
            pct = 100.0 * filtered_out / input_rows
            logging.warning(
                "DataLoader: dropped %d/%d rows (%.1f%%) — cell/drug not in lookup",
                filtered_out,
                input_rows,
                pct,
            )
        if filtered_out > 0 and not return_filtered_data and not is_training:
            logging.warning(
                "create_data_loader filtered out %d/%d rows while return_filtered_data=False. "
                "External labels may be misaligned for this split.",
                filtered_out,
                input_rows,
            )

        if x_data_filtered.empty:
            raise ValueError(
                "No valid data pairs found after filtering. Cannot proceed with an empty dataset."
            )
        if is_training and len(x_data_filtered) < 2:
            raise ValueError(
                "A training split needs at least two samples; the cell encoder's batch "
                f"normalization cannot run on {len(x_data_filtered)}."
            )

        cell_indices, cells = pd.factorize(x_data_filtered["cell_line_name"], sort=False)
        cell_features = np.stack([cell_features_lookup[cell] for cell in cells])
        drug_smiles = np.array(
            x_data_filtered["drug_name"].map(drug_smiles_lookup).tolist()
        )
        targets = y_data_filtered.to_numpy(dtype=np.float32)

        pathway_features_filtered = None
        target_aux_features_filtered = None
        if self.use_pathway_target_features and "drug_id" in x_data_filtered.columns:
            (
                pathway_features_filtered,
                target_aux_features_filtered,
            ) = self._lookup_pathway_target_arrays(x_data_filtered["drug_id"])

        dataset = DrugCellResponseDataset(
            smiles=drug_smiles,
            cell_features=cell_features,
            cell_indices=cell_indices,
            targets=targets,
            sample_weights=sample_weights_filtered,
            group_ids=group_ids_filtered,
            auxiliary_targets=auxiliary_targets_filtered,
            pathway_features=pathway_features_filtered,
            target_aux_features=target_aux_features_filtered,
        )

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_training,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
            drop_last=self._drop_last_training_batch(len(dataset), batch_size, is_training),
        )

        if not is_training and "cell_line_name" in x_data_filtered.columns:
            dataloader.eval_cell_ids = x_data_filtered["cell_line_name"].to_numpy()
            dataloader.eval_targets = np.asarray(targets, dtype=float).reshape(-1)

        drug_shape = ()
        cell_shape = cell_features.shape[1:]

        if return_filtered_data:
            y_original_df = _reset_as_dataframe(
                original_y_data_df if original_y_data_df is not None else y_data_df,
                default_col_name="target",
            )
            y_original_filtered = y_original_df[valid_indices].reset_index(drop=True)
            return (
                drug_shape,
                cell_shape,
                dataloader,
                x_data_filtered,
                y_original_filtered,
            )

        return drug_shape, cell_shape, dataloader

    def _create_parallel_data_loaders(
        self,
        x_train: pd.DataFrame,
        y_train: pd.DataFrame,
        x_val: pd.DataFrame,
        y_val: pd.DataFrame,
        x_test: pd.DataFrame,
        y_test: pd.DataFrame,
        batch_size: int,
        train_cell_features: Union[pd.Series, Dict[str, np.ndarray]],
        train_drug_smiles: pd.Series,
        eval_cell_features: Union[pd.Series, Dict[str, np.ndarray]],
        eval_drug_smiles: pd.Series,
        y_test_actual: pd.DataFrame,
        train_sample_weights: Optional[np.ndarray] = None,
        train_group_ids: Optional[np.ndarray] = None,
        train_auxiliary_targets: Optional[pd.DataFrame] = None,
        val_group_ids: Optional[np.ndarray] = None,
        test_group_ids: Optional[np.ndarray] = None,
        val_cell_features: Optional[Union[pd.Series, Dict[str, np.ndarray]]] = None,
        val_drug_smiles: Optional[pd.Series] = None,
    ) -> Tuple[
        Tuple[Tuple[()], Tuple[int, ...]],
        DataLoader,
        Optional[DataLoader],
        Optional[DataLoader],
        pd.DataFrame,
    ]:
        """Create train/validation/test dataloaders in parallel, skipping the omitted splits."""
        val_cell_features = (
            train_cell_features if val_cell_features is None else val_cell_features
        )
        val_drug_smiles = train_drug_smiles if val_drug_smiles is None else val_drug_smiles

        total_samples = len(x_train) + len(x_val) + len(x_test)
        effective_workers = 1 if total_samples < 5000 else PARALLEL_LOADER_WORKERS
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=effective_workers
        ) as executor:
            future_train = executor.submit(
                self.create_data_loader,
                x_train,
                y_train,
                batch_size,
                train_cell_features,
                train_drug_smiles,
                is_training=True,
                sample_weights=train_sample_weights,
                group_ids=train_group_ids,
                auxiliary_targets=train_auxiliary_targets,
            )
            future_val = (
                executor.submit(
                    self.create_data_loader,
                    x_val,
                    y_val,
                    batch_size,
                    val_cell_features,
                    val_drug_smiles,
                    is_training=False,
                    group_ids=val_group_ids,
                )
                if self.has_validation_split
                else None
            )
            future_test = (
                executor.submit(
                    self.create_data_loader,
                    x_test,
                    y_test,
                    batch_size,
                    eval_cell_features,
                    eval_drug_smiles,
                    is_training=False,
                    group_ids=test_group_ids,
                    return_filtered_data=True,
                    original_y_data_df=y_test_actual,
                )
                if self.has_test_split
                else None
            )

            drug_shape, cell_shape, train_dataset = future_train.result()
            valid_dataset = None if future_val is None else future_val.result()[2]
            if future_test is None:
                test_dataset = None
                x_test_filtered = self._empty_like(x_test)
                y_test_filtered = self._empty_like(y_test_actual)
            else:
                _, _, test_dataset, x_test_filtered, y_test_filtered = future_test.result()

        test_metadata = x_test_filtered.copy()
        if "smiles" not in test_metadata.columns:
            test_metadata["smiles"] = test_metadata["drug_name"].map(eval_drug_smiles)
        test_metadata = self._with_drug_identity(test_metadata)
        for col in y_test_filtered.columns:
            test_metadata[col] = y_test_filtered[col].to_numpy()

        return (
            (drug_shape, cell_shape),
            train_dataset,
            valid_dataset,
            test_dataset,
            test_metadata,
        )
