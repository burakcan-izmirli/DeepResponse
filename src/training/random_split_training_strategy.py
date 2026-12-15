"""Random split training strategy for single and multi-fold cross-validation."""

from __future__ import annotations

import torch

from src.training.base_training_strategy import BaseTrainingStrategy


class RandomSplitTrainingStrategy(BaseTrainingStrategy):
    """Training strategy for random and cross-domain splits."""

    @staticmethod
    def _ranking_enabled(split_type: str, ranking_weight: float) -> bool:
        """Return whether ranking loss is active for this split."""
        return split_type in {"random", "cross_domain"} and ranking_weight > 0

    @staticmethod
    def _resolve_ranking_group_mode(split_type: str, ranking_group_mode: str) -> str:
        mode = str(ranking_group_mode or "auto").lower()
        default_mode = "drug" if split_type in {"random", "cross_domain"} else "cell"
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
            return None

        if split_type == "cross_domain":
            return self._group_ids_from_smiles(smiles, device=self.device)
        return group_ids
