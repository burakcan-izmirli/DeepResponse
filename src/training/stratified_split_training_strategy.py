"""Stratified split training strategy for cell, drug, and drug-cell splits."""

from __future__ import annotations

import torch

from src.training.base_training_strategy import BaseTrainingStrategy


class StratifiedSplitTrainingStrategy(BaseTrainingStrategy):
    """Training strategy for stratified splits."""

    score_selections = True

    def train_and_evaluate_model(self, strategy_creator, dataset_iterator, comet_logger):
        """Train on the supplied stratified folds."""
        return super().train_and_evaluate_model(strategy_creator, dataset_iterator, comet_logger)

    @staticmethod
    def _ranking_enabled(split_type: str, ranking_weight: float) -> bool:
        """Return whether ranking loss is active for this split."""
        return (
            split_type in {"cell_stratified", "drug_stratified", "drug_cell_stratified"}
            and ranking_weight > 0
        )

    @staticmethod
    def _resolve_ranking_group_mode(split_type: str, ranking_group_mode: str) -> str:
        mode = str(ranking_group_mode or "auto").lower()
        default_mode = "drug" if split_type == "cell_stratified" else "cell"
        if mode == "auto":
            return default_mode
        if mode in {"cell", "drug"}:
            return mode
        return default_mode

    def _resolve_batch_group_ids(
        self,
        split_type: str,
        ranking_group_mode: str,
        smiles: list[str],
        group_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if ranking_group_mode == "drug":
            return self._group_ids_from_smiles(smiles, device=self.device)
        if ranking_group_mode == "cell":
            if group_ids is not None:
                return group_ids
            if split_type == "cell_stratified":
                return self._group_ids_from_smiles(smiles, device=self.device)
            return None
        return group_ids
