"""Cross-domain dataset strategy."""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, Optional, Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config.constants import VALIDATION_SPLIT_RATIO
from src.dataset.base_dataset_strategy import BaseDatasetStrategy, load_gene_axis


class CrossDomainDatasetStrategy(BaseDatasetStrategy):
    """Cross-domain dataset strategy."""

    def read_and_shuffle_dataset(self, random_state: Optional[int]) -> Dict[str, Any]:
        """Read and shuffle dataset."""
        dataset_dict = super().read_and_shuffle_dataset(random_state)

        evaluation_dataset_raw = self._read_dataset(self.evaluation_data_path)
        evaluation_dataset_raw = evaluation_dataset_raw.sample(
            frac=1, random_state=random_state
        ).reset_index(drop=True)
        logging.info(
            "Evaluation dataset loaded with %d samples.", len(evaluation_dataset_raw)
        )
        dataset_dict["evaluation_dataset"] = evaluation_dataset_raw
        return dataset_dict

    def split_dataset(
        self,
        dataset: pd.DataFrame,
        evaluation_dataset: pd.DataFrame,
        random_state: Optional[int],
    ) -> Tuple[pd.DataFrame, ...]:
        """Split source data into train/val and use target data as test."""

        dataset_with_identity = self._with_drug_identity(dataset)
        groups = self._pair_group_series(dataset_with_identity)
        x_all = self._select_model_inputs(dataset_with_identity)
        y_all = dataset_with_identity[["pic50"]]

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=VALIDATION_SPLIT_RATIO,
            random_state=random_state,
        )
        train_idx, val_idx = next(splitter.split(x_all, y_all, groups=groups))
        x_train_df = x_all.iloc[train_idx]
        y_train_df = y_all.iloc[train_idx]
        x_val_df = x_all.iloc[val_idx]
        y_val_df = y_all.iloc[val_idx]

        source_pairs = set(groups)
        eval_pairs = self._pair_group_series(evaluation_dataset)
        unseen_mask = ~eval_pairs.isin(source_pairs)
        n_total = len(evaluation_dataset)
        evaluation_dataset = evaluation_dataset.loc[unseen_mask.to_numpy()].reset_index(
            drop=True
        )
        logging.info(
            "Cross-domain evaluation: dropped %d/%d target pairs also present in the "
            "source cohort; %d strictly unseen pairs remain.",
            n_total - len(evaluation_dataset),
            n_total,
            len(evaluation_dataset),
        )
        if evaluation_dataset.empty:
            raise ValueError(
                "No evaluation pairs remain after removing overlap with the source cohort."
            )

        x_test_df = self._select_model_inputs(evaluation_dataset)
        y_test_df = evaluation_dataset[["pic50"]]

        self._validate_r2_prerequisites(y_train_df, y_val_df, y_test_df)
        return x_train_df, x_val_df, x_test_df, y_train_df, y_val_df, y_test_df

    def prepare_dataset(
        self,
        dataset_dict: Dict[str, pd.DataFrame],
        _split_type: Optional[str],
        batch_size: int,
        random_state: Optional[int],
    ) -> Iterator[Tuple[Any, ...]]:
        """Prepare train/val/test loaders for cross-domain validation."""

        dataset, evaluation_dataset = (
            dataset_dict["dataset"],
            dataset_dict["evaluation_dataset"],
        )

        drug_smiles_lookup, cell_features_lookup = self.create_drug_cell_dataset(
            dataset
        )
        eval_drug_smiles_lookup, eval_cell_features_lookup = (
            self.create_drug_cell_dataset(evaluation_dataset)
        )

        train_axis = load_gene_axis(self.data_path)
        eval_axis = load_gene_axis(self.evaluation_data_path)
        train_by_key = {gene.upper(): gene for gene in train_axis}
        eval_by_key = {gene.upper(): gene for gene in eval_axis}
        shared_keys = [
            key for key in (gene.upper() for gene in train_axis) if key in eval_by_key
        ]
        if not shared_keys:
            raise ValueError(
                "No overlapping genes between training and evaluation axes."
            )
        logging.info(
            "Cross-domain gene axis: %d genes shared between the source (%d) and "
            "target (%d) cohorts.",
            len(shared_keys),
            len(train_axis),
            len(eval_axis),
        )
        gene_axis = [train_by_key[k] for k in shared_keys]
        cell_features_lookup = self._align_cell_feature_lookup(
            cell_features_lookup, train_axis, gene_axis
        )
        eval_cell_features_lookup = self._align_cell_feature_lookup(
            eval_cell_features_lookup, eval_axis, [eval_by_key[k] for k in shared_keys]
        )

        allowed_cols = {"drug_name", "cell_line_name", "pic50", "smiles"}
        dataset = dataset[[col for col in dataset.columns if col in allowed_cols]]
        evaluation_dataset = evaluation_dataset[
            [col for col in evaluation_dataset.columns if col in allowed_cols]
        ]

        x_train, x_val, x_test, y_train, y_val, y_test = self.split_dataset(
            dataset, evaluation_dataset, random_state
        )
        y_test_actual = y_test.copy()
        fold_metadata = {"fold_idx": 1, "n_splits": 1, "gene_axis": gene_axis}

        y_train, y_val, y_test, transform_metadata = self._maybe_apply_target_transform(
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            y_test,
        )
        fold_metadata.update(transform_metadata)
        train_auxiliary_targets, auxiliary_metadata = (
            self._build_additive_auxiliary_targets(x_train, y_train)
        )
        fold_metadata.update(auxiliary_metadata)

        combined_df = pd.concat([dataset, evaluation_dataset], ignore_index=True)
        train_cell_ids, val_cell_ids, test_cell_ids = self._encode_cell_identities(
            combined_df,
            x_train,
            x_val,
            x_test,
        )
        train_sample_weights = self._compute_train_sample_weights(dataset.loc[x_train.index])

        mean, std = self._compute_cell_feature_stats(
            cell_features_lookup, x_train["cell_line_name"]
        )
        cell_features_lookup = self._apply_cell_feature_transform(
            cell_features_lookup, mean, std
        )
        eval_cell_features_lookup = self._apply_cell_feature_transform(
            eval_cell_features_lookup,
            mean,
            std,
        )

        result = self._create_parallel_data_loaders(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
            batch_size=batch_size,
            train_cell_features=cell_features_lookup,
            train_drug_smiles=drug_smiles_lookup,
            eval_cell_features=eval_cell_features_lookup,
            eval_drug_smiles=eval_drug_smiles_lookup,
            y_test_actual=y_test_actual,
            train_sample_weights=train_sample_weights,
            train_group_ids=train_cell_ids,
            train_auxiliary_targets=train_auxiliary_targets,
            val_group_ids=val_cell_ids,
            test_group_ids=test_cell_ids,
        )
        (
            loader_shapes,
            train_dataset,
            valid_dataset,
            test_dataset,
            y_test_filtered_with_metadata,
        ) = result
        target_col = y_test_actual.columns[0]
        fold_metadata["test_metadata"] = y_test_filtered_with_metadata.copy()
        y_test_filtered = y_test_filtered_with_metadata[[target_col]].copy()
        yield (
            loader_shapes,
            train_dataset,
            valid_dataset,
            test_dataset,
            y_test_filtered,
            fold_metadata,
        )
