"""Base training strategy with shared training infrastructure."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable as IterableABC
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader

from config.constants import (
    ALLOWED_CHECKPOINT_METRICS,
    BINARY_THRESHOLD,
    CACHE_EMBEDDING_BATCH_MAX,
    CACHE_EMBEDDING_BATCH_MIN,
    COSINE_ETA_MIN_FLOOR,
    COSINE_ETA_MIN_SCALE,
    DIR_CHECKPOINTS,
    DIR_LOGS,
    DIR_PRETRAINED_SELFORMER,
    EARLY_STOP_MIN_DELTA,
    FINETUNE_SCOPES,
    GRAD_CLIP_NORM,
    SAMPLE_WEIGHT_EPS,
    WARM_RESTART_T_0,
    WARM_RESTART_T_MULT,
)
from config.defaults import DefaultConfig
from src.dataset.base_dataset_strategy import load_gene_axis, parse_omics_mask
from src.evaluation import compute_metrics, evaluate_test_metrics
from src.evaluation import shrinkage as drug_mean_shrinkage
from src.models.encoders.drug_encoder import DrugEncoder
from src.models.pretrained_model import build_pretrained_model, save_pretrained_model
from src.models import create_model, model_kwargs_from_config
from utils.seed_setter import set_seed

BEST_VALIDATION_SELECTION = "best validation checkpoint"
LAST_EPOCH_SELECTION = "last epoch"


def _numpy_to_native(obj):
    """Convert numpy scalars to Python types for json.dump."""
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def pairwise_ranking_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    group_ids: torch.Tensor,
    temperature: float = 1.0,
    margin: float = 1e-6,
    max_ranking_samples: int = 128,
) -> tuple[torch.Tensor, int]:
    """Pairwise ranking loss within the same group."""
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    group_ids = group_ids.reshape(-1)
    n_items = y_true.shape[0]
    if n_items < 2:
        return torch.tensor(0.0, device=y_true.device), 0

    if n_items > max_ranking_samples:
        idx = torch.randperm(n_items, device=y_true.device)[:max_ranking_samples]
        y_true = y_true[idx]
        y_pred = y_pred[idx]
        group_ids = group_ids[idx]
        n_items = max_ranking_samples

    diff_true = y_true.unsqueeze(1) - y_true.unsqueeze(0)
    diff_pred = y_pred.unsqueeze(1) - y_pred.unsqueeze(0)
    sign_true = torch.sign(diff_true)

    same_group = group_ids.unsqueeze(1) == group_ids.unsqueeze(0)
    informative = torch.abs(diff_true) > margin

    row_idx = torch.arange(n_items, device=y_true.device).unsqueeze(1)
    col_idx = torch.arange(n_items, device=y_true.device).unsqueeze(0)
    upper_triangle = row_idx < col_idx

    valid_pairs = same_group & informative & upper_triangle
    n_valid = int(valid_pairs.sum().item())
    if n_valid == 0:
        return torch.tensor(0.0, device=y_true.device), 0

    rank_logits = -sign_true * (diff_pred / temperature)
    pair_losses = torch.nn.functional.softplus(rank_logits)
    masked_losses = pair_losses * valid_pairs.float()
    ranking = masked_losses.sum() / n_valid
    return ranking, n_valid


def pearson_correlation_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Batch Pearson loss, minimized when predictions are linearly correlated."""
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    if y_true.numel() < 3:
        return torch.tensor(0.0, device=y_true.device)

    true_centered = y_true - y_true.mean()
    pred_centered = y_pred - y_pred.mean()
    denom = true_centered.norm() * pred_centered.norm()
    if float(denom.detach().cpu()) <= eps:
        return torch.tensor(0.0, device=y_true.device)
    corr = (true_centered * pred_centered).sum() / denom.clamp(min=eps)
    return 1.0 - corr.clamp(min=-1.0, max=1.0)


def prediction_variance_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    min_ratio: float = 0.8,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Penalize under-dispersed predictions relative to target batch variance."""
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    if y_true.numel() < 3:
        return torch.tensor(0.0, device=y_true.device)

    target_std = y_true.std(unbiased=False)
    pred_std = y_pred.std(unbiased=False)
    if float(target_std.detach().cpu()) <= eps:
        return torch.tensor(0.0, device=y_true.device)
    desired_std = float(min_ratio) * target_std
    shortfall = torch.relu(desired_std - pred_std)
    return (shortfall / target_std.clamp(min=eps)).pow(2)


class EarlyStopping:
    """Early stopping with patience."""

    def __init__(
        self,
        patience: int = DefaultConfig().patience,
        min_delta: float = 0.0,
        mode: str = "max",
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float | None = None
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        """Return True when training should stop."""
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            return False

        return (epoch - self.best_epoch) >= self.patience


@dataclass
class BestValidationState:
    """Best validation snapshot tracked during training."""

    val_loss: float
    val_pcc: float
    val_scc: float
    val_r2: float
    monitor_score: float


class BaseTrainingStrategy(ABC):
    """Abstract base class for training strategies."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.checkpoint_dir = DIR_CHECKPOINTS
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        self._last_cell_input_shape: tuple = ()
        self._last_fold_metadata: dict = {}
        self._last_fold_idx: int = 1
        self._last_train_samples: int = 0
        self._shrinkage_by_fold: dict[str, dict] = {}
        self._run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_pid{os.getpid()}"
        self._log_run_id = f"{now.strftime('%Y-%m-%d_%H-%M-%S')}_pid{os.getpid()}"

    score_selections = False

    @staticmethod
    @abstractmethod
    def _ranking_enabled(split_type: str, ranking_weight: float) -> bool:
        """Return whether the split supports ranking regularization."""

    def train_and_evaluate_model(
        self,
        strategy_creator,
        dataset_input,
        comet_logger,
    ) -> list[dict[str, float | str]]:
        """Train and evaluate model across one or multiple folds."""
        logging.info("Run isolation ID: %s", self._run_id)
        all_fold_results: list[dict[str, float | str]] = []

        model = None
        initial_weights = None
        trainable = ()

        for fold_idx, data_fold in enumerate(
            self._iter_data_folds(dataset_input), start=1
        ):
            if model is None:
                dims = self._unpack_fold_data(data_fold, fold_idx)[0]
                _, cell_input_shape = dims
                model = self._create_training_model(strategy_creator, cell_input_shape)
                if strategy_creator.n_splits > 1:
                    initial_weights = io.BytesIO()
                    torch.save(model.state_dict(), initial_weights)
                    trainable = tuple(p.requires_grad for p in model.parameters())
            else:
                if initial_weights is None:
                    raise ValueError("Received multiple folds for a single-split run.")
                initial_weights.seek(0)
                model.load_state_dict(torch.load(initial_weights, map_location="cpu", weights_only=True))
                # Staged unfreezing changes flags that state_dict does not store.
                for param, enabled in zip(model.parameters(), trainable):
                    param.requires_grad_(enabled)

            all_fold_results.append(
                self._train_and_evaluate_single_fold(
                    strategy_creator=strategy_creator,
                    data_fold=data_fold,
                    fold_idx=fold_idx,
                    comet_logger=comet_logger,
                    model=model,
                )
            )

        self._log_final_cv_results(all_fold_results, comet_logger)
        self._save_artifacts(strategy_creator, all_fold_results)
        self._export_model(strategy_creator)
        return all_fold_results

    def _train_and_evaluate_single_fold(
        self,
        strategy_creator,
        data_fold,
        fold_idx: int,
        comet_logger,
        model: nn.Module | None = None,
    ) -> dict[str, float | str]:
        """Run one fold end-to-end and return test metrics."""
        split_name = str(strategy_creator.split_type).replace("_", " ").title()
        logging.info("%s", "=" * 60)
        logging.info(
            "Starting Training (%s Split) | Fold %d",
            split_name,
            fold_idx,
        )
        logging.info("%s", "=" * 60)
        self._seed_fold(strategy_creator, fold_idx)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        (
            dims,
            train_data,
            valid_data,
            test_data,
            y_test_df,
            fold_metadata,
        ) = self._unpack_fold_data(data_fold, fold_idx)
        _, cell_input_shape = dims

        if model is None:
            model = self._create_training_model(strategy_creator, cell_input_shape)

        train_loader = self._get_dataloader(train_data)
        val_loader = self._optional_dataloader(valid_data)
        test_loader = self._optional_dataloader(test_data)
        self._record_fold_context(
            fold_metadata=fold_metadata,
            fold_idx=fold_idx,
            train_loader=train_loader,
        )

        mask = parse_omics_mask(strategy_creator.omics_mask)
        if not all(mask):
            model.noise_mask = torch.tensor(mask, device=self.device).view(1, -1, 1)
        self._enable_cached_drug_embeddings(
            strategy_creator,
            model,
            train_loader,
            val_loader,
            test_loader,
        )

        optimizer = self._create_optimizer(
            model,
            lr=strategy_creator.learning_rate,
            weight_decay=strategy_creator.weight_decay,
        )
        scheduler, _scheduler_mode = self._create_scheduler(
            strategy_creator, optimizer, len(train_loader)
        )
        checkpoint_path = self._get_checkpoint_path(strategy_creator, fold_idx)
        logging.info("Checkpoint path: %s", checkpoint_path)
        split_type = str(strategy_creator.split_type)
        ranking_weight = float(strategy_creator.ranking_weight)

        train_summary = self._run_training_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            n_epochs=strategy_creator.epochs,
            checkpoint_path=checkpoint_path,
            fold_idx=fold_idx,
            comet_logger=comet_logger,
            use_amp=bool(strategy_creator.use_amp),
            patience=int(strategy_creator.patience),
            checkpoint_metric=str(strategy_creator.checkpoint_metric),
            bounded_output=str(strategy_creator.bounded_output),
            bounded_output_mode=str(strategy_creator.bounded_output_mode),
            bounded_output_center=float(strategy_creator.bounded_output_center),
            bounded_output_scale=float(strategy_creator.bounded_output_scale),
            bounded_output_tau=float(strategy_creator.bounded_output_tau),
            bounded_output_std_factor=float(
                strategy_creator.bounded_output_std_factor
            ),
            bounded_output_min_scale=float(
                strategy_creator.bounded_output_min_scale
            ),
            use_ranking=self._ranking_enabled(split_type, ranking_weight),
            ranking_weight=ranking_weight,
            ranking_group_mode=str(strategy_creator.ranking_group_mode),
            variance_loss_weight=float(strategy_creator.variance_loss_weight),
            variance_loss_min_ratio=float(strategy_creator.variance_loss_min_ratio),
            response_decomposition=str(
                getattr(strategy_creator, "response_decomposition", "none")
            ),
            drug_aux_loss_weight=float(
                getattr(strategy_creator, "drug_aux_loss_weight", 0.0)
            ),
            drug_correlation_loss_weight=float(
                getattr(strategy_creator, "drug_correlation_loss_weight", 0.0)
            ),
            cell_aux_loss_weight=float(
                getattr(strategy_creator, "cell_aux_loss_weight", 0.0)
            ),
            target_aux_loss_weight=float(
                getattr(strategy_creator, "target_aux_loss_weight", 0.0)
            ),
            target_aux_pos_weight=float(
                getattr(strategy_creator, "target_aux_pos_weight", 5.0)
            ),
            split_type=split_type,
            unfreeze_epoch=int(strategy_creator.unfreeze_epoch),
            unfreeze_layers=int(strategy_creator.unfreeze_layers),
            unfreeze_lr_factor=float(strategy_creator.unfreeze_lr_factor),
            swa_start_pct=float(strategy_creator.swa_start_pct),
            swa_lr=float(strategy_creator.swa_lr),
        )

        self._load_best_checkpoint(model, checkpoint_path)
        if bool(getattr(strategy_creator, "drug_mean_shrinkage", False)):
            self._record_drug_mean_shrinkage(
                strategy_creator=strategy_creator,
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                fold_metadata=fold_metadata,
                train_summary=train_summary,
                checkpoint_path=checkpoint_path,
                fold_idx=fold_idx,
            )
        if test_loader is None:
            return dict(train_summary)

        return self._evaluate_fold_checkpoints(
            strategy_creator=strategy_creator,
            model=model,
            test_loader=test_loader,
            y_test_df=y_test_df,
            fold_metadata=fold_metadata,
            train_summary=train_summary,
            checkpoint_path=checkpoint_path,
            fold_idx=fold_idx,
            comet_logger=comet_logger,
            score_selections=self.score_selections,
        )

    @staticmethod
    def _unpack_fold_data(data_fold, fold_idx: int):
        """Validate and unpack a fold tuple."""
        if isinstance(data_fold, (tuple, list)) and len(data_fold) >= 5:
            dims, train_data, valid_data, test_data, y_test_df = data_fold[:5]
            metadata_raw = data_fold[5] if len(data_fold) > 5 else {}
            fold_metadata = metadata_raw if isinstance(metadata_raw, dict) else {}
            return dims, train_data, valid_data, test_data, y_test_df, fold_metadata

        raise ValueError(
            f"Unexpected data fold format at fold {fold_idx}: {type(data_fold)}"
        )

    def _iter_data_folds(self, dataset_input):
        """Yield one or multiple folds from dataset input."""
        if isinstance(dataset_input, tuple):
            yield dataset_input
            return

        if isinstance(dataset_input, IterableABC):
            yielded = False
            for fold in dataset_input:
                yielded = True
                yield fold
            if not yielded:
                raise ValueError("Dataset iterator yielded no folds.")
            return

        raise ValueError(f"Unexpected dataset_input format: {type(dataset_input)}")

    def _load_best_checkpoint(self, model: nn.Module, checkpoint_path: str) -> None:
        """Load best-checkpoint weights into model; raises if checkpoint is missing."""
        if not os.path.exists(checkpoint_path):
            logging.critical("Checkpoint file not found: %s", checkpoint_path)
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        logging.info("Loaded %s from epoch %s", checkpoint.get("selection_rule", "checkpoint"), checkpoint.get("epoch", "n/a"))

    @staticmethod
    def _flatten_targets(y_test_df) -> np.ndarray:
        """Convert test targets to a flattened numpy vector."""
        if hasattr(y_test_df, "values"):
            return y_test_df.values.flatten()
        return np.asarray(y_test_df).flatten()

    @staticmethod
    @abstractmethod
    def _resolve_ranking_group_mode(split_type: str, ranking_group_mode: str) -> str:
        """Resolve the effective ranking group mode for this strategy."""

    @abstractmethod
    def _resolve_batch_group_ids(
        self,
        split_type: str,
        ranking_group_mode: str,
        smiles: list[str],
        group_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Resolve group IDs for a training batch."""

    @staticmethod
    def _resolve_checkpoint_metric(checkpoint_metric: str) -> str:
        """Resolve and validate checkpoint/early-stop monitor metric."""
        metric = str(checkpoint_metric or "auto").lower()
        if metric == "auto":
            return "val_loss"
        if metric in ALLOWED_CHECKPOINT_METRICS:
            return metric
        logging.warning(
            "Unknown checkpoint metric '%s'. Falling back to 'val_loss'. Allowed: %s",
            metric,
            sorted(ALLOWED_CHECKPOINT_METRICS),
        )
        return "val_loss"

    @staticmethod
    def _monitor_score_from_validation(
        monitor_metric: str,
        val_loss: float,
        val_metrics: dict[str, float],
    ) -> float:
        """Extract monitor score from validation outputs."""
        score = (
            float(val_metrics.get("r2", float("nan")))
            if monitor_metric == "val_r2"
            else float(val_loss)
        )
        if np.isfinite(score):
            return score
        fallback = -float("inf") if monitor_metric == "val_r2" else float("inf")
        logging.warning(
            "Validation monitor '%s' is non-finite (value=%s). Using fallback=%s.",
            monitor_metric,
            score,
            fallback,
        )
        return fallback

    @classmethod
    def _build_checkpoint_policy(
        cls,
        checkpoint_metric: str,
        patience: int,
        min_delta: float,
    ) -> tuple[str, str, EarlyStopping, BestValidationState]:
        """Create monitor policy, early stopper, and best-state container."""
        monitor_metric = cls._resolve_checkpoint_metric(checkpoint_metric)
        monitor_mode = "max" if monitor_metric == "val_r2" else "min"
        early_stopping = EarlyStopping(
            patience=patience,
            mode=monitor_mode,
            min_delta=min_delta,
        )
        best_state = BestValidationState(
            val_loss=float("inf"),
            val_pcc=-float("inf"),
            val_scc=-float("inf"),
            val_r2=-float("inf"),
            monitor_score=(-float("inf") if monitor_mode == "max" else float("inf")),
        )
        return monitor_metric, monitor_mode, early_stopping, best_state

    @staticmethod
    def _compute_train_epoch_metrics(
        train_preds_list: list[torch.Tensor],
        train_targets_list: list[torch.Tensor],
    ) -> tuple[dict[str, float], float]:
        """Compute train metrics and mse from collected batch outputs."""
        if not train_preds_list or not train_targets_list:
            raise ValueError("Training DataLoader yielded no batches.")

        train_preds_np = torch.cat(train_preds_list).float().cpu().numpy().reshape(-1)
        train_targets_np = torch.cat(train_targets_list).float().cpu().numpy().reshape(-1)
        train_metrics = compute_metrics(
            train_targets_np,
            train_preds_np,
            binary_threshold=BINARY_THRESHOLD,
        )
        train_mse = float(np.mean((train_targets_np - train_preds_np) ** 2))
        train_metrics["mse"] = train_mse
        return train_metrics, train_mse

    def _update_best_checkpoint(
        self,
        *,
        monitor_metric: str,
        monitor_mode: str,
        val_loss: float,
        val_metrics: dict[str, float],
        best_state: BestValidationState,
        epoch: int,
        model: nn.Module,
        optimizer: optim.Optimizer,
        checkpoint_path: str,
        save_optimizer_state: bool = False,
    ) -> tuple[float, bool]:
        """Update best-state and persist checkpoint when monitor improves."""
        val_pcc = float(val_metrics["pcc"])
        val_scc = float(val_metrics["scc"])
        val_r2 = float(val_metrics["r2"])
        monitor_score = self._monitor_score_from_validation(
            monitor_metric=monitor_metric,
            val_loss=float(val_loss),
            val_metrics=val_metrics,
        )
        improved = (
            monitor_score > best_state.monitor_score
            if monitor_mode == "max"
            else monitor_score < best_state.monitor_score
        )
        if not improved:
            return monitor_score, False

        best_state.monitor_score = monitor_score
        best_state.val_loss = float(val_loss)
        best_state.val_pcc = val_pcc
        best_state.val_scc = val_scc
        best_state.val_r2 = val_r2
        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_metrics": val_metrics,
            "val_loss": val_loss,
            "val_pcc": val_pcc,
            "val_scc": val_scc,
            "val_r2": val_r2,
            "monitor_metric": monitor_metric,
            "monitor_score": float(monitor_score),
        }
        if save_optimizer_state:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(payload, checkpoint_path)
        return monitor_score, True

    @staticmethod
    def _log_best_model_saved(
        monitor_metric: str,
        best_state: BestValidationState,
    ) -> None:
        """Log best-model checkpoint event."""
        logging.info(
            "  ✓ Best model saved (%s=%.4f, Val Loss=%.4f, R2=%.4f, PCC=%.4f, SCC=%.4f)",
            monitor_metric,
            best_state.monitor_score,
            best_state.val_loss,
            best_state.val_r2,
            best_state.val_pcc,
            best_state.val_scc,
        )

    @staticmethod
    def _log_early_stopping(
        epoch: int,
        early_stopping: EarlyStopping,
        monitor_metric: str,
    ) -> None:
        """Log early stopping event."""
        logging.info(
            "Early stopping at epoch %d (best epoch=%d, best %s=%.4f)",
            epoch,
            early_stopping.best_epoch,
            monitor_metric,
            (
                float(early_stopping.best_score)
                if early_stopping.best_score is not None
                else float("nan")
            ),
        )

    @staticmethod
    def _best_state_to_summary(
        monitor_metric: str,
        best_state: BestValidationState,
    ) -> dict[str, float | str]:
        """Build train summary payload from best-state values."""
        return {
            "best_val_loss": float(best_state.val_loss),
            "best_val_pcc": float(best_state.val_pcc),
            "best_val_scc": float(best_state.val_scc),
            "best_val_r2": float(best_state.val_r2),
            "best_monitor_metric": str(monitor_metric),
            "best_monitor_score": float(best_state.monitor_score),
        }

    @staticmethod
    def _attach_best_summary_to_test_metrics(
        test_metrics: dict,
        train_summary: dict[str, float | str],
    ) -> None:
        """Attach best-validation fields into test metrics."""
        keys = (
            "best_val_loss",
            "best_val_pcc",
            "best_val_scc",
            "best_val_r2",
            "best_monitor_metric",
            "best_monitor_score",
        )
        for key in keys:
            if key not in train_summary:
                continue
            value = train_summary[key]
            test_metrics[key] = str(value) if key == "best_monitor_metric" else float(value)

    def _resolve_sample_weight(self, batch) -> torch.Tensor | None:
        """Extract sample weights from batch."""
        sample_weight = batch.get("sample_weight")
        if sample_weight is None:
            return None
        return sample_weight.to(self.device)

    def _resolve_group_ids(self, batch) -> torch.Tensor | None:
        """Extract group ids from batch."""
        group_ids = batch.get("group_id")
        if group_ids is None:
            return None
        return group_ids.to(self.device).long()

    @staticmethod
    def _optimizer_step(
        *,
        loss: torch.Tensor,
        optimizer: optim.Optimizer,
        scaler: torch.amp.GradScaler,
        model: nn.Module,
        grad_clip_norm: float,
    ) -> bool:
        """Run backward + optimizer step."""
        if scaler.is_enabled():
            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            new_scale = scaler.get_scale()
            return not (new_scale < prev_scale)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        return True

    @staticmethod
    def _sync_scheduler_lr_lists(scheduler, optimizer: optim.Optimizer) -> None:
        """Ensure scheduler lr lists match optimizer param-group count."""
        if scheduler is None:
            return

        n_groups = len(optimizer.param_groups)
        for attr in ("base_lrs", "max_lrs", "_last_lr"):
            values = getattr(scheduler, attr, None)
            if values is None:
                continue
            if not isinstance(values, list):
                try:
                    values = list(values)
                except TypeError:
                    continue
            if len(values) >= n_groups:
                setattr(scheduler, attr, values)
                continue
            for idx in range(len(values), n_groups):
                values.append(float(optimizer.param_groups[idx].get("lr", 0.0)))
            setattr(scheduler, attr, values)

    @staticmethod
    def _staged_unfreeze(
        model: nn.Module,
        optimizer: optim.Optimizer,
        epoch: int,
        unfreeze_epoch: int,
        unfreeze_layers: int,
        unfreeze_lr_factor: float,
        scheduler=None,
    ):
        """Optionally unfreeze encoder layers at a specified epoch."""
        if unfreeze_epoch < 0 or epoch != unfreeze_epoch or unfreeze_layers <= 0:
            return

        drug_encoder = getattr(model, "drug_encoder", None)
        if drug_encoder is None or not hasattr(drug_encoder, "_configure_trainable_layers"):
            logging.warning("Staged unfreeze requested but drug_encoder missing _configure_trainable_layers")
            return

        try:
            tracked_params = {id(p) for group in optimizer.param_groups for p in group["params"]}
            drug_encoder._configure_trainable_layers(unfreeze_layers)

            new_params = [
                p for p in drug_encoder.parameters()
                if p.requires_grad and id(p) not in tracked_params
            ]
            if new_params:
                base_lr = optimizer.param_groups[0]["lr"]
                new_group = {"params": new_params, "lr": base_lr}
                for key in (
                    "initial_lr",
                    "max_lr",
                    "min_lr",
                    "max_momentum",
                    "base_momentum",
                    "swa_lr",
                ):
                    if key in optimizer.param_groups[0]:
                        new_group[key] = optimizer.param_groups[0][key]
                optimizer.add_param_group(new_group)
                BaseTrainingStrategy._sync_scheduler_lr_lists(scheduler, optimizer)
                logging.info("Added %d newly unfrozen params to optimizer", len(new_params))

            if unfreeze_lr_factor > 0 and unfreeze_lr_factor != 1.0:
                for group in optimizer.param_groups:
                    group["lr"] *= unfreeze_lr_factor
                if scheduler is not None:
                    if hasattr(scheduler, "base_lrs"):
                        scheduler.base_lrs = [lr * unfreeze_lr_factor for lr in scheduler.base_lrs]
                    if hasattr(scheduler, "max_lrs"):
                        scheduler.max_lrs = [lr * unfreeze_lr_factor for lr in scheduler.max_lrs]
                    if hasattr(scheduler, "_last_lr"):
                        scheduler._last_lr = [lr * unfreeze_lr_factor for lr in scheduler._last_lr]
            logging.info("Staged unfreeze applied at epoch %d: layers=%d, lr_factor=%.4f", epoch, unfreeze_layers, unfreeze_lr_factor)
        except Exception as exc:
            logging.warning("Failed to apply staged unfreeze at epoch %d: %s", epoch, exc)

    @staticmethod
    def _compute_weighted_huber(
        criterion_train: nn.Module,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute sample-weighted Huber loss."""
        loss_matrix = criterion_train(predictions, targets)
        if loss_matrix.ndim > 1:
            reduce_dims = tuple(range(1, loss_matrix.ndim))
            per_sample = loss_matrix.mean(dim=reduce_dims)
        else:
            per_sample = loss_matrix

        if sample_weight is None:
            return per_sample.mean()

        weights = sample_weight.reshape(-1).float()
        weights = torch.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0).clamp(min=0.0)
        weights = weights / weights.mean().clamp(min=SAMPLE_WEIGHT_EPS)
        return (per_sample * weights).mean()

    @staticmethod
    def _extract_targets_from_train_loader(train_loader: DataLoader) -> np.ndarray:
        """Extract all target values from a training DataLoader."""
        dataset = getattr(train_loader, "dataset", None)
        targets = getattr(dataset, "targets", None)
        if targets is not None:
            return np.asarray(targets, dtype=np.float32).reshape(-1)

        target_chunks = []
        for batch in train_loader:
            target_chunks.append(batch["response"].detach().cpu().numpy().reshape(-1))
        if not target_chunks:
            return np.asarray([], dtype=np.float32)
        return np.concatenate(target_chunks, axis=0).astype(np.float32, copy=False)

    @staticmethod
    def _group_ids_from_smiles(smiles: list[str], device: str | torch.device) -> torch.Tensor:
        """Map SMILES strings to integer group IDs."""
        ids: dict[str, int] = {}
        mapped = []
        for smi in smiles:
            if smi not in ids:
                ids[smi] = len(ids)
            mapped.append(ids[smi])
        return torch.tensor(mapped, dtype=torch.long, device=device)

    def _configure_bounded_output(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        bounded_output: str,
        bounded_output_mode: str,
        bounded_output_center: float,
        bounded_output_scale: float,
        bounded_output_tau: float,
        bounded_output_std_factor: float,
        bounded_output_min_scale: float,
    ) -> None:
        """Configure tanh output bounding from training statistics."""
        if bounded_output != "tanh":
            return
        if not hasattr(model, "set_output_bounds"):
            return

        center = bounded_output_center
        scale = bounded_output_scale
        tau = max(bounded_output_tau, 1e-6)

        if bounded_output_mode == "train_stats_fixed":
            targets = self._extract_targets_from_train_loader(train_loader)
            finite = np.isfinite(targets)
            if finite.any():
                valid_targets = targets[finite]
                center = float(valid_targets.mean())
                scale = max(
                    bounded_output_min_scale,
                    bounded_output_std_factor * float(valid_targets.std()),
                )
            else:
                center = 0.0
                scale = max(bounded_output_min_scale, 1.0)
        else:
            scale = max(scale, bounded_output_min_scale)

        model.set_output_bounds(center=center, scale=scale, tau=tau)
        logging.info("Bounded output configured: mode=%s center=%.4f scale=%.4f tau=%.4f", bounded_output_mode, center, scale, tau)

    @staticmethod
    def _seed_fold(strategy_creator, fold_idx: int) -> None:
        """Seed fold training randomness from init_seed (fallback random_state) and the fold index."""
        init_seed = getattr(strategy_creator, "init_seed", None)
        if init_seed is None:
            init_seed = strategy_creator.random_state
        fold_seed = int(init_seed) * 100 + int(fold_idx)
        set_seed(fold_seed)
        logging.info(
            "Fold %d training seed=%d (init_seed=%s, partition_seed=%s)",
            fold_idx,
            fold_seed,
            init_seed,
            strategy_creator.random_state,
        )

    def _configure_additive_decomposition(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        response_decomposition: str,
    ) -> None:
        """Configure additive prediction baseline from train-fold target statistics."""
        if response_decomposition != "dual_view_additive":
            return
        if not hasattr(model, "set_additive_global_mean"):
            raise ValueError(
                f"{response_decomposition} requested but model does not support it."
            )

        targets = self._extract_targets_from_train_loader(train_loader)
        finite = np.isfinite(targets)
        if not finite.any():
            raise ValueError(
                f"Cannot configure {response_decomposition}: train targets are non-finite."
            )
        global_mean = float(targets[finite].mean())
        model.set_additive_global_mean(global_mean)
        logging.info(
            "%s decomposition enabled: global_mean=%.4f",
            response_decomposition,
            global_mean,
        )

    @staticmethod
    def _frozen_module_names(finetune_scope: str) -> tuple[str, ...]:
        """Name the model submodules a fine-tuning scope keeps fixed."""
        scope = str(finetune_scope or "full").lower()
        if scope not in FINETUNE_SCOPES:
            raise ValueError(
                f"Unknown finetune_scope: {finetune_scope!r}. Allowed: {sorted(FINETUNE_SCOPES)}"
            )
        if scope == "head":
            return ("drug_encoder", "cell_encoder")
        if scope == "cell_head":
            return ("drug_encoder",)
        return ()

    def _apply_finetune_scope(self, model: nn.Module, finetune_scope: str) -> None:
        """Freeze the submodules of the requested fine-tuning scope and record them."""
        frozen_names = self._frozen_module_names(finetune_scope)
        model._frozen_module_names = list(frozen_names)
        for name in frozen_names:
            module = getattr(model, name, None)
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = False
        self._freeze_modules_for_eval(model)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logging.info(
            "Fine-tuning scope '%s': %s of %s parameters trainable, frozen modules: %s",
            finetune_scope,
            f"{trainable:,}",
            f"{total:,}",
            ", ".join(frozen_names) or "none",
        )
        if trainable == 0:
            raise ValueError(
                f"Fine-tuning scope '{finetune_scope}' leaves no trainable parameter."
            )

    @staticmethod
    def _freeze_modules_for_eval(model: nn.Module) -> None:
        """Keep frozen submodules in evaluation mode so their buffers and dropout stay fixed."""
        for name in getattr(model, "_frozen_module_names", ()):
            module = getattr(model, name, None)
            if module is not None:
                module.eval()

    def _create_training_model(self, strategy_creator, cell_input_shape: tuple) -> nn.Module:
        """Create the fold model, starting from a pretrained model when given."""
        self._last_cell_input_shape = tuple(cell_input_shape)
        pretrained = strategy_creator.get_pretrained_model()
        if pretrained is None:
            return create_model(
                **model_kwargs_from_config(strategy_creator, cell_input_shape),
                device=self.device,
            )

        expected = tuple(pretrained.architecture["cell_input_shape"])
        if tuple(cell_input_shape) != expected:
            raise ValueError(
                f"The pretrained model expects cell features of shape {expected}, but this "
                f"dataset provides {tuple(cell_input_shape)}."
            )
        model = build_pretrained_model(pretrained, self.device)
        model.train()
        self._apply_finetune_scope(model, str(strategy_creator.finetune_scope))
        return model

    def _create_optimizer(self, model: nn.Module, lr: float, weight_decay: float) -> optim.Optimizer:
        """Create AdamW optimizer, skipping frozen params."""
        encoder_params = []
        head_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "drug_encoder" in name or "cell_encoder" in name:
                encoder_params.append(param)
            else:
                head_params.append(param)

        param_groups = []
        if encoder_params:
            param_groups.append({"params": encoder_params, "lr": lr * 0.1})
        param_groups.append({"params": head_params, "lr": lr})
        return optim.AdamW(param_groups, weight_decay=weight_decay)

    def _create_scheduler(self, strategy_creator, optimizer, steps_per_epoch: int):
        """Create learning rate scheduler."""
        eta_min = max(
            strategy_creator.learning_rate * COSINE_ETA_MIN_SCALE,
            COSINE_ETA_MIN_FLOOR,
        )

        if strategy_creator.trainable_encoder_layers == 0:
            logging.info("Scheduler selected: CosineAnnealingLR (epoch-step, stl=0)")
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=strategy_creator.epochs,
                eta_min=eta_min,
            )
            return scheduler, "epoch"

        t_0 = int(getattr(strategy_creator, "warm_restarts_t0", WARM_RESTART_T_0))
        t_mult = int(getattr(strategy_creator, "warm_restarts_t_mult", WARM_RESTART_T_MULT))
        logging.info(
            "Scheduler selected: CosineAnnealingWarmRestarts "
            "(epoch-step, T_0=%d, T_mult=%d, eta_min=%.2e)",
            t_0, t_mult, eta_min,
        )
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=t_0,
            T_mult=t_mult,
            eta_min=eta_min,
        )
        return scheduler, "epoch"

    def _resolve_drug_embedding(self, batch, model: nn.Module) -> torch.Tensor:
        """Resolve drug embedding from cache or encoder."""
        cached = batch.get("drug_embedding")
        if cached is not None:
            return model.drug_encoder.projection(cached.to(self.device))
        return model.drug_encoder.encode_smiles(batch["smiles"]).to(self.device)

    def _forward_batch(
        self,
        model: nn.Module,
        batch,
        return_components: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Run a single model forward pass for a prepared batch."""
        cell_features = batch["cell_features"].to(self.device)
        drug_emb = self._resolve_drug_embedding(batch, model)
        pathway_features = batch.get("pathway_features")
        if pathway_features is not None:
            pathway_features = pathway_features.to(self.device)
        return model(
            drug_emb,
            cell_features,
            return_components=return_components,
            pathway_features=pathway_features,
        )

    @torch.no_grad()
    def _update_bn_for_swa(
        self,
        loader: DataLoader,
        swa_model: AveragedModel,
    ) -> None:
        """Recompute BatchNorm statistics for the SWA-averaged model."""
        momenta: dict[nn.Module, float | None] = {}
        for module in swa_model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if not any(
                    param.requires_grad for param in module.parameters(recurse=False)
                ):
                    continue
                module.reset_running_stats()
                momenta[module] = module.momentum
                module.momentum = None

        if not momenta:
            return

        swa_model.train()
        self._freeze_modules_for_eval(swa_model.module)
        for batch in loader:
            self._forward_batch(swa_model.module, batch)

        for module, momentum in momenta.items():
            module.momentum = momentum

    def _batch_targets(self, batch) -> torch.Tensor:
        """Extract response targets from a batch."""
        return batch["response"].to(self.device).reshape(-1, 1)

    def _batch_optional_targets(self, batch, key: str) -> torch.Tensor | None:
        values = batch.get(key)
        if values is None:
            return None
        return values.to(self.device).reshape(-1, 1)

    @staticmethod
    def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
        """Detach and move tensor to cpu numpy array."""
        return tensor.detach().float().cpu().numpy()

    @torch.no_grad()
    def _evaluate(self, model: nn.Module, data_loader: DataLoader, criterion_eval: nn.Module):
        """Evaluate model on validation/test data."""
        model.eval()
        all_predictions = []
        all_targets = []
        total_loss = 0.0
        n_samples = 0

        for batch in data_loader:
            targets = self._batch_targets(batch)
            predictions = self._forward_batch(model, batch)
            loss = criterion_eval(predictions, targets)

            batch_n = int(targets.shape[0])
            total_loss += float(loss.item()) * batch_n
            n_samples += batch_n
            all_predictions.append(self._tensor_to_numpy(predictions))
            all_targets.append(self._tensor_to_numpy(targets))

        if not all_predictions:
            raise ValueError("Evaluation DataLoader yielded no batches.")

        all_predictions_np = np.concatenate(all_predictions, axis=0).flatten()
        all_targets_np = np.concatenate(all_targets, axis=0).flatten()
        avg_loss = total_loss / max(1, n_samples)
        metrics = compute_metrics(all_targets_np, all_predictions_np, binary_threshold=BINARY_THRESHOLD)
        metrics["loss"] = float(avg_loss)
        cell_ids = getattr(data_loader, "eval_cell_ids", None)
        eval_targets = getattr(data_loader, "eval_targets", None)
        if cell_ids is not None and eval_targets is not None:
            if len(cell_ids) != len(all_targets_np):
                raise RuntimeError(
                    f"evaluation alignment broken: {len(cell_ids)} cell ids vs "
                    f"{len(all_targets_np)} predictions")
            if not np.allclose(eval_targets, all_targets_np, atol=1e-4, rtol=0):
                raise RuntimeError(
                    "evaluation alignment broken: loader targets do not match the "
                    "prediction order, so per-cell grouping would be wrong")
        if cell_ids is not None and len(cell_ids) == len(all_targets_np):
            value, n_groups = self._per_cell_scc(all_targets_np, all_predictions_np, cell_ids)
            metrics["per_cell_scc"] = value
            metrics["per_cell_scc_n_groups"] = n_groups
        return float(avg_loss), metrics

    def _update_selection_checkpoints(
        self,
        *,
        val_metrics: dict,
        val_loss: float,
        epoch: int,
        model: nn.Module,
        checkpoint_path: str,
        state: dict,
    ) -> None:
        """Save rolling best-validation-RMSE and per-cell-SCC checkpoints beside the main one."""
        candidates = (
            ("val_rmse", float(val_metrics.get("rmse", float("nan"))), "min"),
            ("val_per_cell_scc", float(val_metrics.get("per_cell_scc", float("nan"))), "max"),
        )
        for name, score, mode in candidates:
            if not np.isfinite(score):
                continue
            best = state.get(name, {}).get("score")
            better = (best is None
                      or (score < best if mode == "min" else score > best))
            if not better:
                continue
            record = {
                "score": score,
                "epoch": epoch,
                "selection_rule": f"best {name} ({mode})",
                "val_loss": val_loss,
                "val_rmse": float(val_metrics.get("rmse", float("nan"))),
                "val_flat_pcc": float(val_metrics.get("pcc", float("nan"))),
                "val_flat_scc": float(val_metrics.get("scc", float("nan"))),
                "val_per_cell_scc": float(val_metrics.get("per_cell_scc", float("nan"))),
                "n_valid_cells": int(val_metrics.get("per_cell_scc_n_groups", 0)),
            }
            state[name] = record
            torch.save(
                {"model_state_dict": model.state_dict(), **record},
                f"{checkpoint_path}.sel_{name}",
            )

    def _score_selection_checkpoints(
        self,
        *,
        checkpoint_path: str,
        model: nn.Module,
        test_loader,
        fold_metadata: dict,
        fold_results_dir,
        collect_components: bool,
        fold_idx,
        partition_seed: int = -1,
        init_seed: int = -1,
    ) -> None:
        """Write test predictions for each validation-selection checkpoint."""
        import glob
        import json as _json

        for path in sorted(glob.glob(f"{checkpoint_path}.sel_*")):
            selection = path.rsplit(".sel_", 1)[-1]
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
            except Exception as exc:
                logging.warning("Could not load selection checkpoint %s: %s", path, exc)
                continue

            y_pred, _ = self._predict_with_components(
                model, test_loader, collect_components=collect_components
            )
            y_pred = self._apply_target_inverse_transform(y_pred, fold_metadata)

            meta = fold_metadata.get("test_metadata")
            if meta is None:
                logging.warning("No test metadata; cannot write predictions for %s", selection)
                continue
            frame = pd.DataFrame(meta).reset_index(drop=True).copy()
            if len(frame) != len(y_pred):
                logging.warning(
                    "Selection '%s': %d metadata rows vs %d predictions — not written",
                    selection, len(frame), len(y_pred),
                )
                continue
            frame["y_pred"] = np.asarray(y_pred).reshape(-1)
            if "pic50" in frame.columns and "y_true" not in frame.columns:
                frame["y_true"] = frame["pic50"].astype(float)
            frame.insert(0, "checkpoint_epoch", ckpt.get("epoch"))
            frame.insert(0, "selection", selection)
            frame.insert(0, "fold", fold_idx)
            frame.insert(0, "init_seed", init_seed)
            frame.insert(0, "partition_seed", partition_seed)
            frame.insert(0, "method", "DeepResponse")

            out_dir = Path(fold_results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            frame.to_csv(out_dir / f"sample_predictions_{selection}.csv", index=False)
            provenance = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
            provenance.update({
                "method": "DeepResponse",
                "fold": fold_idx,
                "partition_seed": partition_seed,
                "init_seed": init_seed,
                "checkpoint_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                "test_row_count": int(len(frame)),
                "training_completed": True,
            })
            (out_dir / f"selection_provenance_{selection}.json").write_text(
                _json.dumps(provenance, indent=2, default=str)
            )
            logging.info(
                "Selection '%s': scored test at epoch %s, %d rows",
                selection, ckpt.get("epoch"), len(frame),
            )

    def _evaluate_fold_checkpoints(
        self,
        *,
        strategy_creator,
        model: nn.Module,
        test_loader: DataLoader,
        y_test_df,
        fold_metadata: dict,
        train_summary: dict,
        checkpoint_path: str,
        fold_idx: int,
        comet_logger,
        score_selections: bool,
    ) -> dict:
        """Score the best, selection and SWA checkpoints on the test fold."""
        collect_components = (
            str(getattr(strategy_creator, "response_decomposition", "none"))
            == "dual_view_additive"
        )
        y_true = self._flatten_targets(y_test_df)
        fold_results_dir = self._get_fold_results_dir(strategy_creator, fold_idx)

        def score(tag, output_dir, logger):
            y_pred, components = self._predict_with_components(
                model, test_loader, collect_components=collect_components
            )
            y_pred = self._apply_target_inverse_transform(y_pred, fold_metadata)
            return evaluate_test_metrics(
                y_true,
                y_pred,
                logger,
                split_type=str(strategy_creator.split_type),
                trainable_encoder_layers=int(strategy_creator.trainable_encoder_layers),
                data_source=str(strategy_creator.data_source),
                fold_idx=tag,
                output_dir=output_dir,
                sample_metadata=self._metadata_with_prediction_components(
                    fold_metadata.get("test_metadata"), components
                ),
            )

        test_metrics = score(fold_idx, fold_results_dir, comet_logger)
        self._attach_best_summary_to_test_metrics(test_metrics, train_summary)

        if score_selections:
            init_seed = getattr(strategy_creator, "init_seed", None)
            self._score_selection_checkpoints(
                checkpoint_path=checkpoint_path,
                model=model,
                test_loader=test_loader,
                fold_metadata=fold_metadata,
                fold_results_dir=fold_results_dir,
                collect_components=collect_components,
                fold_idx=fold_idx,
                partition_seed=int(strategy_creator.random_state),
                init_seed=int(init_seed if init_seed is not None else strategy_creator.random_state),
            )
            self._load_best_checkpoint(model, checkpoint_path)

        swa_checkpoint_path = str(train_summary.get("swa_checkpoint_path", ""))
        if swa_checkpoint_path and os.path.exists(swa_checkpoint_path):
            self._load_best_checkpoint(model, swa_checkpoint_path)
            swa_metrics = score(f"{fold_idx}_swa", fold_results_dir / "swa", None)
            for key, value in swa_metrics.items():
                if isinstance(value, (int, float, np.generic)):
                    test_metrics[f"swa_{key}"] = float(value)
            self._load_best_checkpoint(model, checkpoint_path)

        if self._shrinkage_by_fold.get(str(fold_idx)):
            self._score_validation_selected(
                strategy_creator=strategy_creator,
                model=model,
                test_loader=test_loader,
                y_true=y_true,
                fold_metadata=fold_metadata,
                fold_results_dir=fold_results_dir,
                collect_components=collect_components,
                checkpoint_path=checkpoint_path,
                fold_idx=fold_idx,
                test_metrics=test_metrics,
            )
            self._load_best_checkpoint(model, checkpoint_path)

        return test_metrics

    def _score_validation_selected(
        self,
        *,
        strategy_creator,
        model: nn.Module,
        test_loader: DataLoader,
        y_true,
        fold_metadata: dict,
        fold_results_dir: Path,
        collect_components: bool,
        checkpoint_path: str,
        fold_idx: int,
        test_metrics: dict,
    ) -> None:
        """Score the checkpoint and alpha a fold chose on validation, beside the other channels."""
        record = self._shrinkage_by_fold[str(fold_idx)]
        channel = str(record.get("checkpoint", "native"))
        selected_path = (
            checkpoint_path if channel == "native"
            else self._swa_checkpoint_path(checkpoint_path)
        )
        if not os.path.exists(selected_path):
            logging.warning(
                "Fold %d selected its %s checkpoint, but %s is missing, so no "
                "validation-selected test predictions were written.",
                fold_idx,
                channel,
                selected_path,
            )
            return
        meta = fold_metadata.get("test_metadata")
        if meta is None:
            logging.warning(
                "Fold %d has no test metadata, so validation-selected predictions cannot be "
                "matched to their drugs.",
                fold_idx,
            )
            return
        frame = pd.DataFrame(meta).reset_index(drop=True).copy()
        if "smiles" not in frame.columns:
            logging.warning(
                "Fold %d test metadata carries no smiles column, so the drug of each row is "
                "unknown and shrinkage cannot be applied to the test predictions.",
                fold_idx,
            )
            return

        self._load_best_checkpoint(model, selected_path)
        y_pred, components = self._predict_with_components(
            model, test_loader, collect_components=collect_components
        )
        y_pred = self._apply_target_inverse_transform(y_pred, fold_metadata)
        if len(frame) != len(y_pred):
            logging.warning(
                "Fold %d: %d metadata rows against %d validation-selected predictions, so none "
                "were written.",
                fold_idx,
                len(frame),
                len(y_pred),
            )
            return

        shrunk, known, unknown, candidate = drug_mean_shrinkage.apply_metadata(
            y_pred,
            frame["smiles"].astype(str).to_numpy(),
            record,
            drug_mean_shrinkage.SELECTED_CHANNEL,
        )
        out_dir = Path(fold_results_dir) / "validation_selected"
        out_dir.mkdir(parents=True, exist_ok=True)
        selected_metrics = evaluate_test_metrics(
            y_true,
            shrunk,
            None,
            split_type=str(strategy_creator.split_type),
            trainable_encoder_layers=int(strategy_creator.trainable_encoder_layers),
            data_source=str(strategy_creator.data_source),
            fold_idx=f"{fold_idx}_validation_selected",
            output_dir=out_dir,
            sample_metadata=self._metadata_with_prediction_components(meta, components),
        )
        for key, value in selected_metrics.items():
            if isinstance(value, (int, float, np.generic)):
                test_metrics[f"validation_selected_{key}"] = float(value)
        test_metrics["validation_selected_alpha"] = float(candidate["alpha"])

        (out_dir / "validation_selected_provenance.json").write_text(
            json.dumps(
                {
                    "fold": int(fold_idx),
                    "partition_seed": int(strategy_creator.random_state),
                    "selected": str(record["selected"]),
                    "alpha": float(candidate["alpha"]),
                    "validation_rmse": float(candidate["validation_rmse"]),
                    "checkpoint": str(selected_path),
                    "checkpoint_sha256": hashlib.sha256(
                        Path(selected_path).read_bytes()
                    ).hexdigest(),
                    "test_rows": int(len(frame)),
                    "test_rows_with_training_drug": int(known),
                    "test_rows_left_raw": int(unknown),
                    "selection_metric": "validation_rmse",
                },
                indent=2,
            )
        )
        logging.info(
            "Fold %d validation-selected test output: %s at alpha %.2f, %d of %d test rows "
            "shrunk",
            fold_idx,
            record["selected"],
            float(candidate["alpha"]),
            known,
            len(frame),
        )

    @staticmethod
    def _per_cell_scc(y_true, y_pred, cell_ids, min_n: int = 10):
        """Return mean per-cell Spearman over cells with at least min_n varying rows, and the cell count."""
        frame = pd.DataFrame({"t": y_true, "p": y_pred, "c": cell_ids})
        values = []
        for _, group in frame.groupby("c"):
            if len(group) < min_n or group["t"].std() == 0 or group["p"].std() == 0:
                continue
            rho = spearmanr(group["t"], group["p"])[0]
            if np.isfinite(rho):
                values.append(rho)
        return (float(np.mean(values)) if values else float("nan")), len(values)

    @torch.no_grad()
    def _predict(self, model: nn.Module, data_loader: DataLoader) -> np.ndarray:
        """Run inference and return predictions as numpy array."""
        model.eval()
        outputs = []
        for batch in data_loader:
            predictions = self._forward_batch(model, batch)
            outputs.append(self._tensor_to_numpy(predictions))
        if not outputs:
            raise ValueError("Prediction DataLoader yielded no batches.")
        return np.concatenate(outputs, axis=0).flatten()

    @torch.no_grad()
    def _predict_with_components(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        collect_components: bool = False,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run inference and optionally collect per-sample component diagnostics."""
        if not collect_components:
            return self._predict(model, data_loader), {}

        model.eval()
        outputs = []
        component_chunks: dict[str, list[np.ndarray]] = {}
        for batch in data_loader:
            components = self._forward_batch(model, batch, return_components=True)
            predictions = components["prediction"]
            outputs.append(self._tensor_to_numpy(predictions))
            for key in ("drug_effect", "cell_effect", "interaction"):
                value = components.get(key)
                if value is None:
                    continue
                component_chunks.setdefault(key, []).append(self._tensor_to_numpy(value))

        if not outputs:
            raise ValueError("Prediction DataLoader yielded no batches.")

        predictions_np = np.concatenate(outputs, axis=0).flatten()
        components_np = {
            key: np.concatenate(chunks, axis=0).flatten()
            for key, chunks in component_chunks.items()
            if chunks
        }
        return predictions_np, components_np

    @staticmethod
    def _metadata_with_prediction_components(
        sample_metadata,
        components: dict[str, np.ndarray],
    ):
        """Attach prediction component diagnostics to metadata artifact."""
        if not components:
            return sample_metadata
        if sample_metadata is None or not isinstance(sample_metadata, pd.DataFrame):
            return sample_metadata
        out = sample_metadata.reset_index(drop=True).copy()
        for key, values in components.items():
            values = np.asarray(values).reshape(-1)
            if len(values) != len(out):
                logging.warning(
                    "Skipping component column %s due length mismatch (%d != %d).",
                    key,
                    len(values),
                    len(out),
                )
                continue
            out[key] = values
        return out

    def _enable_cached_drug_embeddings(
        self,
        strategy_creator,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        test_loader: DataLoader | None,
    ) -> None:
        """Cache only pooled SELFormer features so projection weights still receive gradients."""
        encoder = model.drug_encoder
        if not isinstance(encoder, DrugEncoder):
            return
        if strategy_creator.unfreeze_epoch > 0 and strategy_creator.unfreeze_layers > 0:
            return
        if any(p.requires_grad for p in encoder.backbone.parameters()):
            return

        loaders = [
            loader for loader in (train_loader, val_loader, test_loader) if loader is not None
        ]
        smiles_set: set[str] = set()
        for loader in loaders:
            dataset = getattr(loader, "dataset", None)
            smiles_values = getattr(dataset, "smiles", None)
            if smiles_values is None:
                continue
            for value in smiles_values:
                smiles_set.add(value.decode("utf-8") if isinstance(value, bytes) else str(value))
        unique_smiles = sorted(smiles_set)
        if not unique_smiles:
            return

        cache_batch_size = max(
            CACHE_EMBEDDING_BATCH_MIN,
            min(CACHE_EMBEDDING_BATCH_MAX, int(strategy_creator.batch_size)),
        )
        logging.info("Frozen encoder cache enabled: precomputing %d unique drug embeddings (batch=%d).", len(unique_smiles), cache_batch_size)

        was_training = encoder.backbone.training
        encoder.backbone.eval()
        cache = {}
        try:
            with torch.no_grad():
                for start in range(0, len(unique_smiles), cache_batch_size):
                    chunk = unique_smiles[start : start + cache_batch_size]
                    tokens = encoder.tokenize(encoder.smiles_to_selfies(chunk))
                    pooled = encoder.pool_backbone(tokens["input_ids"], tokens["attention_mask"])
                    cache.update(zip(chunk, pooled.float().cpu()))
        finally:
            encoder.backbone.train(was_training)

        for loader in loaders:
            dataset = getattr(loader, "dataset", None)
            if dataset is not None and hasattr(dataset, "cached_drug_embeddings"):
                dataset.cached_drug_embeddings = cache
        logging.info("Frozen encoder cache ready: %d embeddings attached to dataloaders.", len(cache))

    @staticmethod
    def _get_dataloader(data) -> DataLoader:
        """Validate that data is a DataLoader."""
        if isinstance(data, DataLoader):
            return data
        raise ValueError(f"Expected DataLoader, got {type(data)}")

    @classmethod
    def _optional_dataloader(cls, data) -> DataLoader | None:
        """Validate a loader that is absent for the splits a training mode omits."""
        return None if data is None else cls._get_dataloader(data)

    def _run_prefix(self, strategy_creator) -> str:
        """Prefix used for checkpoint directories."""
        parts = [strategy_creator.data_source]
        if strategy_creator.evaluation_source:
            parts.append(f"to_{strategy_creator.evaluation_source}")
        parts.extend([strategy_creator.split_type, f"stl{strategy_creator.trainable_encoder_layers}"])
        parts.extend(self._training_mode_part(strategy_creator))
        parts.append(self._run_id)
        return "_".join(parts)

    @staticmethod
    def _training_mode_part(strategy_creator) -> list[str]:
        """Name the training mode in output paths so non-standard runs stay apart."""
        training_mode = str(getattr(strategy_creator, "training_mode", "standard"))
        return [] if training_mode == "standard" else [training_mode]

    @staticmethod
    def _has_test_metrics(strategy_creator) -> bool:
        """Return whether this run scored a test split at all."""
        return str(getattr(strategy_creator, "training_mode", "standard")) == "standard"

    def _log_prefix(self, strategy_creator) -> str:
        """Prefix used for result artifacts (matches log filename format)."""
        parts = [strategy_creator.data_source]
        if strategy_creator.evaluation_source:
            parts.append(f"to_{strategy_creator.evaluation_source}")
        parts.append(strategy_creator.split_type)
        parts.extend(self._training_mode_part(strategy_creator))
        parts.append(self._log_run_id)
        return "_".join(parts)

    def _get_run_dir(self, strategy_creator, create: bool = False) -> Path:
        """Resolve per-run output directory path."""
        run_dir = Path(self.checkpoint_dir) / self._run_prefix(strategy_creator)
        if create:
            run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _get_checkpoint_path(self, strategy_creator, fold_idx: int) -> str:
        """Generate checkpoint path for a fold."""
        return str(self._get_run_dir(strategy_creator, create=True) / f"fold{fold_idx}.pt")

    @staticmethod
    def _swa_checkpoint_path(checkpoint_path: str | Path) -> str:
        """Path the SWA average of a fold is written to, beside that fold's checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        return str(
            checkpoint_path.with_name(
                f"{checkpoint_path.stem}_swa{checkpoint_path.suffix}"
            )
        )

    def _get_fold_results_dir(self, strategy_creator, fold_idx: int) -> Path:
        return self._get_run_dir(strategy_creator, create=False) / "results" / str(fold_idx)

    @staticmethod
    def _save_last_epoch_checkpoint(
        *,
        model: nn.Module,
        checkpoint_path: str,
        epoch: int,
    ) -> None:
        """Save the final weights of a run that had no validation set to select on."""
        torch.save(
            {
                "epoch": int(epoch),
                "model_state_dict": model.state_dict(),
                "selection_rule": LAST_EPOCH_SELECTION,
            },
            checkpoint_path,
        )
        logging.info(
            "Saved the epoch %d weights as this run's result: %s", epoch, checkpoint_path
        )

    @staticmethod
    def _save_swa_checkpoint(
        *,
        model_state_dict: dict,
        checkpoint_path: str,
        swa_n_averaged: int = 0,
        swa_start_epoch: int,
        swa_last_epoch: int,
        source_checkpoint_path: str = "",
    ) -> None:
        """Save SWA weights with metadata describing the averaged weights themselves."""
        payload = {
            "model_state_dict": model_state_dict,
            "swa": True,
            "swa_n_averaged": int(swa_n_averaged),
            "swa_start_epoch": int(swa_start_epoch),
            "swa_last_epoch": int(swa_last_epoch),
            "epoch": int(swa_last_epoch),
            "selection_rule": "stochastic weight averaging",
            "source_checkpoint": str(source_checkpoint_path),
        }
        torch.save(payload, checkpoint_path)

    def _record_fold_context(
        self,
        *,
        fold_metadata: dict,
        fold_idx: int,
        train_loader: DataLoader,
    ) -> None:
        """Record what --export_model needs about the fold, independently of any evaluation."""
        self._last_fold_metadata = dict(fold_metadata)
        self._last_fold_idx = int(fold_idx)
        self._last_train_samples = int(len(train_loader.dataset))

    def _collect_validation_rows(self, model: nn.Module, val_loader: DataLoader):
        """Predictions, targets and SMILES of the validation rows, in one pass and one order."""
        model.eval()
        predictions, targets, smiles = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                predictions.append(self._tensor_to_numpy(self._forward_batch(model, batch)))
                targets.append(self._tensor_to_numpy(self._batch_targets(batch)))
                smiles.extend(batch["smiles"])
        if not predictions:
            raise ValueError("The validation DataLoader yielded no batches.")
        return (
            np.concatenate(predictions).ravel(),
            np.concatenate(targets).ravel(),
            smiles,
        )

    def _record_drug_mean_shrinkage(
        self,
        *,
        strategy_creator,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        fold_metadata: dict,
        train_summary: dict,
        checkpoint_path: str,
        fold_idx: int,
    ) -> None:
        """Choose this fold's shrinkage on validation alone and store it for inference."""
        if val_loader is None:
            logging.warning(
                "Fold %d held out no validation rows, so no shrinkage was chosen.", fold_idx
            )
            return
        train_dataset = train_loader.dataset
        train_identities = drug_mean_shrinkage.drug_identities(train_dataset.smiles)
        train_targets = self._apply_target_inverse_transform(
            self._tensor_to_numpy(train_dataset.targets).ravel(), fold_metadata
        )
        means = drug_mean_shrinkage.train_drug_means(train_identities, train_targets)

        swa_checkpoint_path = str(train_summary.get("swa_checkpoint_path", ""))
        sources = [("native", checkpoint_path)]
        if swa_checkpoint_path and os.path.exists(swa_checkpoint_path):
            sources.append(("swa", swa_checkpoint_path))

        candidates: dict[str, dict] = {}
        validation_rows = 0
        for channel, path in sources:
            self._load_best_checkpoint(model, path)
            predictions, targets, smiles = self._collect_validation_rows(model, val_loader)
            predictions = self._apply_target_inverse_transform(predictions, fold_metadata)
            targets = self._apply_target_inverse_transform(targets, fold_metadata)
            identities = drug_mean_shrinkage.drug_identities(smiles)
            validation_rows = int(targets.size)
            alpha, shrunk_rmse = drug_mean_shrinkage.select_alpha(
                predictions, identities, means, targets
            )
            candidates[channel] = {
                "alpha": 1.0,
                "checkpoint": channel,
                "validation_rmse": drug_mean_shrinkage.rmse(predictions, targets),
            }
            candidates[f"{channel}+shrinkage"] = {
                "alpha": float(alpha),
                "checkpoint": channel,
                "validation_rmse": float(shrunk_rmse),
            }
        self._load_best_checkpoint(model, checkpoint_path)

        selected = drug_mean_shrinkage.select_channel(
            {name: record["validation_rmse"] for name, record in candidates.items()}
        )
        metadata = drug_mean_shrinkage.build_metadata(
            means=means,
            candidates=candidates,
            selected=selected,
            fold_idx=fold_idx,
            partition_seed=int(strategy_creator.random_state),
            train_rows=int(train_targets.size),
            validation_rows=validation_rows,
        )
        self._shrinkage_by_fold[str(fold_idx)] = metadata
        results_dir = self._get_fold_results_dir(strategy_creator, fold_idx)
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "drug_mean_shrinkage.json").write_text(json.dumps(metadata, indent=2))
        logging.info(
            "Fold %d shrinkage: selected %s (alpha=%.2f, validation RMSE %.6f) over %s, "
            "%d training drugs",
            fold_idx,
            selected,
            metadata["alpha"],
            candidates[selected]["validation_rmse"],
            ", ".join(
                f"{name} {record['validation_rmse']:.6f}" for name, record in candidates.items()
            ),
            len(means),
        )

    def _export_model(self, strategy_creator) -> None:
        """Write the checkpoint this run selected as a pretrained model directory."""
        output_dir = getattr(strategy_creator, "export_model", None)
        if not output_dir:
            return
        if int(strategy_creator.n_splits) > 1:
            raise ValueError(
                f"--export_model trained {strategy_creator.n_splits} folds, and picking "
                "one of them would be arbitrary. Export from a single training run "
                "(--n_splits 1)."
            )

        training_mode = str(getattr(strategy_creator, "training_mode", "standard"))
        dataset_strategy = strategy_creator.dataset_strategy
        stats = getattr(dataset_strategy, "cell_feature_stats", None)
        if stats is None:
            raise ValueError(
                "The dataset strategy recorded no cell feature statistics, so a pretrained model "
                "cannot be written."
            )
        pretrained = strategy_creator.get_pretrained_model()
        if pretrained is None:
            architecture = model_kwargs_from_config(
                strategy_creator, self._last_cell_input_shape
            )
            gene_axis = self._last_fold_metadata.get("gene_axis") or load_gene_axis(dataset_strategy.data_path)
            selformer_source = DIR_PRETRAINED_SELFORMER
        else:
            architecture = dict(pretrained.architecture)
            gene_axis = pretrained.gene_axis
            selformer_source = pretrained.tokenizer_dir or DIR_PRETRAINED_SELFORMER

        checkpoint_path = self._get_checkpoint_path(strategy_creator, self._last_fold_idx)
        metadata = self._last_fold_metadata
        shrinkage = self._shrinkage_by_fold.get(str(self._last_fold_idx), {})
        if shrinkage.get("checkpoint") == "swa":
            swa_path = self._swa_checkpoint_path(checkpoint_path)
            if not os.path.exists(swa_path):
                raise FileNotFoundError(
                    f"Fold {self._last_fold_idx} selected its SWA checkpoint on validation, but "
                    f"{swa_path} is missing, so the selected weights cannot be exported."
                )
            checkpoint_path = swa_path
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if pretrained is not None and pretrained.drug_mean_shrinkage and not shrinkage:
            logging.warning(
                "The model being fine-tuned carries shrinkage metadata, which does not "
                "describe this run's weights or training rows and is not carried over. "
                "Re-run with --drug_mean_shrinkage to fit it on this run's validation rows."
            )
        save_pretrained_model(
            output_dir,
            state_dict=checkpoint["model_state_dict"],
            architecture=architecture,
            gene_axis=gene_axis,
            omics_mask=[float(value) for value in str(strategy_creator.omics_mask).split(",")],
            cell_feature_mean=stats[0],
            cell_feature_std=stats[1],
            target_transform=str(metadata.get("target_transform", "none")),
            target_mean=float(metadata.get("target_mean", 0.0)),
            drug_mean_shrinkage=shrinkage,
            provenance={
                "run_id": self._run_id,
                "data_source": str(strategy_creator.data_source),
                "split_type": str(strategy_creator.split_type),
                "training_mode": training_mode,
                "model_selection": str(
                    checkpoint.get("selection_rule")
                    or (
                        LAST_EPOCH_SELECTION
                        if training_mode == "full"
                        else BEST_VALIDATION_SELECTION
                    )
                ),
                "train_samples": int(self._last_train_samples),
                "epochs": int(strategy_creator.epochs),
                "partition_seed": int(strategy_creator.random_state),
                "fold": int(self._last_fold_idx),
                "source_checkpoint": str(checkpoint_path),
                "epoch": int(checkpoint.get("epoch", 0)),
                "pretrained_model": str(getattr(strategy_creator, "pretrained_model", "") or ""),
                "finetune_scope": (
                    str(strategy_creator.finetune_scope) if pretrained is not None else ""
                ),
            },
            selformer_source=selformer_source,
        )

    @staticmethod
    def _apply_target_inverse_transform(
        predictions: np.ndarray,
        fold_metadata: dict,
    ) -> np.ndarray:
        """Inverse-transform predictions when residual targets were used."""
        transform = str(fold_metadata.get("target_transform", "none")).lower()
        if transform == "residual" or fold_metadata.get("residual_target"):
            target_mean = float(
                fold_metadata.get(
                    "target_mean",
                    fold_metadata.get("fallback_global_mean", 0.0),
                )
            )
            return predictions + target_mean
        return predictions

    @staticmethod
    def _compute_cv_stats(
        all_fold_results: list[dict],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
        """Compute per-metric mean, std and contributing fold count across folds."""
        cv_mean: dict[str, float] = {}
        cv_std: dict[str, float] = {}
        cv_n_folds: dict[str, int] = {}
        fold_count = len(all_fold_results)
        keys = dict.fromkeys(key for result in all_fold_results for key in result)
        for key in keys:
            values = [
                float(result[key]) for result in all_fold_results
                if isinstance(result.get(key), (int, float, np.generic))
                and np.isfinite(float(result[key]))
            ]
            if not values:
                continue
            cv_mean[key] = float(np.mean(values))
            cv_std[key] = float(np.std(values))
            cv_n_folds[key] = len(values)
            if len(values) < fold_count:
                logging.warning(
                    "Metric '%s' averaged over %d of %d folds; the remaining folds did not "
                    "report a finite value.",
                    key, len(values), fold_count,
                )
        return cv_mean, cv_std, cv_n_folds

    def _save_artifacts(self, strategy_creator, all_fold_results: list[dict]):
        """Save results JSON."""
        if not all_fold_results:
            return

        log_dir = Path(DIR_LOGS)
        log_dir.mkdir(parents=True, exist_ok=True)
        cv_mean, cv_std, cv_n_folds = self._compute_cv_stats(all_fold_results)

        payload = {
            "args": vars(strategy_creator.args),
            "fold_count": len(all_fold_results),
            "fold_results": all_fold_results,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "cv_n_folds": cv_n_folds,
        }
        if len(all_fold_results) == 1 and self._has_test_metrics(strategy_creator):
            payload["test_metrics"] = all_fold_results[0]

        results_path = log_dir / f"{self._log_prefix(strategy_creator)}_results.json"
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=True, default=_numpy_to_native)
        logging.info("Saved results artifact: %s", results_path)

    def _log_final_cv_results(self, all_fold_results: list[dict], comet_logger):
        """Log aggregated CV results."""
        if not all_fold_results:
            return

        cv_mean, cv_std, cv_n_folds = self._compute_cv_stats(all_fold_results)
        fold_count = len(all_fold_results)
        logging.info("%s", "=" * 60)
        logging.info("Cross-Validation Results Summary" if fold_count > 1 else "Single-Fold Results Summary")
        logging.info("%s", "=" * 60)

        for key in cv_mean:
            contributing = cv_n_folds.get(key, fold_count)
            if contributing < fold_count:
                logging.info(
                    "%s: %.4f ± %.4f (%d/%d folds)",
                    key, cv_mean[key], cv_std[key], contributing, fold_count,
                )
            else:
                logging.info("%s: %.4f ± %.4f", key, cv_mean[key], cv_std[key])
            if comet_logger:
                comet_logger.log_metrics({f"cv_mean_{key}": cv_mean[key], f"cv_std_{key}": cv_std[key]})

    def _run_training_loop(
        self,
        *,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        optimizer: optim.Optimizer,
        scheduler,
        n_epochs: int,
        checkpoint_path: str,
        fold_idx: int,
        comet_logger,
        use_amp: bool,
        patience: int,
        checkpoint_metric: str,
        bounded_output: str,
        bounded_output_mode: str,
        bounded_output_center: float,
        bounded_output_scale: float,
        bounded_output_tau: float,
        bounded_output_std_factor: float,
        bounded_output_min_scale: float,
        use_ranking: bool,
        ranking_weight: float,
        ranking_group_mode: str,
        variance_loss_weight: float,
        variance_loss_min_ratio: float,
        response_decomposition: str,
        drug_aux_loss_weight: float,
        drug_correlation_loss_weight: float,
        cell_aux_loss_weight: float,
        split_type: str,
        unfreeze_epoch: int,
        unfreeze_layers: int,
        unfreeze_lr_factor: float,
        swa_start_pct: float = 0.0,
        swa_lr: float = 1e-5,
        target_aux_loss_weight: float = 0.0,
        target_aux_pos_weight: float = 5.0,
    ) -> dict[str, float | str]:
        """Shared training loop used by all training strategies, with or without validation."""
        validate = val_loader is not None
        criterion_train = nn.SmoothL1Loss(reduction="none")
        criterion_eval = nn.SmoothL1Loss()
        target_aux_enabled = float(target_aux_loss_weight) > 0.0
        target_aux_criterion = None
        if target_aux_enabled:
            target_aux_criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(
                    float(target_aux_pos_weight), device=self.device
                )
            )
        response_decomposition = str(response_decomposition or "none").lower()
        additive_weights = (
            drug_aux_loss_weight,
            drug_correlation_loss_weight,
            cell_aux_loss_weight,
        )
        if response_decomposition == "none" and any(
            weight > 0.0 for weight in additive_weights
        ):
            raise ValueError(
                "Auxiliary decomposition losses require "
                "response_decomposition='dual_view_additive'."
            )
        if response_decomposition == "dual_view_additive" and bounded_output != "none":
            raise ValueError(
                f"response_decomposition='{response_decomposition}' "
                "requires bounded_output='none'."
            )
        selection_state: dict = {}

        monitor_metric, monitor_mode, early_stopping, best_state = (
            self._build_checkpoint_policy(
                checkpoint_metric=checkpoint_metric,
                patience=patience,
                min_delta=EARLY_STOP_MIN_DELTA,
            )
        )
        effective_group_mode = self._resolve_ranking_group_mode(
            split_type=split_type,
            ranking_group_mode=ranking_group_mode,
        )
        if validate:
            logging.info(
                "Checkpoint/Early-stop policy: monitor=%s mode=%s",
                monitor_metric,
                monitor_mode,
            )
        else:
            logging.info(
                "No validation set: training runs the full %d epochs and the last epoch is kept.",
                n_epochs,
            )

        self._configure_bounded_output(
            model=model,
            train_loader=train_loader,
            bounded_output=bounded_output,
            bounded_output_mode=bounded_output_mode,
            bounded_output_center=bounded_output_center,
            bounded_output_scale=bounded_output_scale,
            bounded_output_tau=bounded_output_tau,
            bounded_output_std_factor=bounded_output_std_factor,
            bounded_output_min_scale=bounded_output_min_scale,
        )
        self._configure_additive_decomposition(
            model=model,
            train_loader=train_loader,
            response_decomposition=response_decomposition,
        )

        if use_ranking:
            logging.info(
                "Ranking regularization: ENABLED (weight=%.4f, group_mode=%s, split=%s)",
                ranking_weight,
                effective_group_mode,
                split_type,
            )
        else:
            logging.info(
                "Ranking regularization: DISABLED (split=%s)",
                split_type,
            )

        amp_enabled = bool(use_amp and self.device == "cuda")
        amp_device = "cuda" if self.device == "cuda" else "cpu"
        scaler = torch.amp.GradScaler(amp_device, enabled=amp_enabled)

        swa_enabled = 0.0 < swa_start_pct < 1.0
        swa_start_epoch = max(1, int(n_epochs * swa_start_pct)) if swa_enabled else n_epochs + 1
        swa_checkpoint_path = self._swa_checkpoint_path(checkpoint_path)
        swa_model: AveragedModel | None = None
        swa_scheduler: SWALR | None = None
        swa_n_averaged = 0
        swa_last_epoch = 0
        last_epoch = 0
        if swa_enabled:
            swa_model = AveragedModel(model, device=self.device)
            swa_scheduler = SWALR(optimizer, swa_lr=swa_lr)
            try:
                for group in optimizer.param_groups:
                    if "swa_lr" not in group:
                        raise KeyError(
                            f"Param group missing 'swa_lr' key before training starts. "
                            f"Group keys: {list(group.keys())}"
                        )
            except Exception as exc:
                raise RuntimeError(f"SWA setup validation failed: {exc}") from exc
            logging.info(
                "SWA enabled: averaging begins at epoch %d/%d (pct=%.2f, swa_lr=%.2e)",
                swa_start_epoch, n_epochs, swa_start_pct, swa_lr,
            )

        for epoch in range(1, n_epochs + 1):
            if hasattr(model, "set_training_progress"):
                model.set_training_progress(epoch=epoch, total_epochs=n_epochs)
            self._staged_unfreeze(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                unfreeze_epoch=unfreeze_epoch,
                unfreeze_layers=unfreeze_layers,
                unfreeze_lr_factor=unfreeze_lr_factor,
            )
            current_lr = max(group.get("lr", 0.0) for group in optimizer.param_groups)
            start_time = time.time()
            model.train()
            self._freeze_modules_for_eval(model)

            batch_losses = []
            train_preds_list = []
            train_targets_list = []

            for batch in train_loader:
                targets = self._batch_targets(batch)
                smiles = batch["smiles"]
                sample_weight = self._resolve_sample_weight(batch)

                group_ids = self._resolve_group_ids(batch)
                rank_group_ids = self._resolve_batch_group_ids(
                    split_type=split_type,
                    ranking_group_mode=effective_group_mode,
                    smiles=smiles,
                    group_ids=group_ids,
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(amp_device, enabled=amp_enabled):
                    if response_decomposition == "dual_view_additive" or target_aux_enabled:
                        components = self._forward_batch(
                            model,
                            batch,
                            return_components=True,
                        )
                        predictions = components["prediction"]
                    else:
                        components = {}
                        predictions = self._forward_batch(model, batch)
                    huber_loss = self._compute_weighted_huber(
                        criterion_train,
                        predictions,
                        targets,
                        sample_weight,
                    )

                    rank_loss = torch.tensor(0.0, device=self.device)
                    if use_ranking and rank_group_ids is not None:
                        rank_loss, _ = pairwise_ranking_loss(
                            targets.squeeze(-1),
                            predictions.squeeze(-1),
                            rank_group_ids,
                        )

                    variance_loss = torch.tensor(0.0, device=self.device)
                    if variance_loss_weight > 0.0:
                        variance_loss = prediction_variance_loss(
                            targets,
                            predictions,
                            min_ratio=variance_loss_min_ratio,
                        )

                    drug_aux_loss = torch.tensor(0.0, device=self.device)
                    if drug_aux_loss_weight > 0.0 or drug_correlation_loss_weight > 0.0:
                        drug_target = self._batch_optional_targets(
                            batch,
                            "drug_marginal_target",
                        )
                        if drug_target is None:
                            raise ValueError(
                                "Batch is missing drug_marginal_target for "
                                f"{response_decomposition}."
                            )
                    if drug_aux_loss_weight > 0.0:
                        drug_aux_loss = self._compute_weighted_huber(
                            criterion_train,
                            components["drug_effect"],
                            drug_target,
                            sample_weight,
                        )

                    drug_corr_loss = torch.tensor(0.0, device=self.device)
                    if drug_correlation_loss_weight > 0.0:
                        drug_corr_loss = pearson_correlation_loss(
                            drug_target,
                            components["drug_effect"],
                        )

                    cell_aux_loss = torch.tensor(0.0, device=self.device)
                    if cell_aux_loss_weight > 0.0:
                        cell_target = self._batch_optional_targets(
                            batch,
                            "cell_effect_target",
                        )
                        if cell_target is None:
                            raise ValueError(
                                "Batch is missing cell_effect_target for "
                                f"{response_decomposition}."
                            )
                        cell_aux_loss = self._compute_weighted_huber(
                            criterion_train,
                            components["cell_effect"],
                            cell_target,
                            sample_weight,
                        )

                    target_aux_loss = torch.tensor(0.0, device=self.device)
                    if target_aux_enabled:
                        target_logits = components.get("target_logits")
                        target_aux_features = batch.get("target_aux_features")
                        if target_logits is None:
                            raise ValueError(
                                "target_aux_loss is enabled but the model did not "
                                "return 'target_logits'. Check use_target_aux_loss "
                                "and that the pathway/target npz exists."
                            )
                        if target_aux_features is None:
                            raise ValueError(
                                "target_aux_loss is enabled but the batch is missing "
                                "'target_aux_features'. Check use_pathway_target_features."
                            )
                        target_aux_features = target_aux_features.to(
                            device=target_logits.device,
                            dtype=target_logits.dtype,
                        )
                        target_aux_loss = target_aux_criterion(
                            target_logits, target_aux_features
                        )

                    loss = (
                        huber_loss
                        + (ranking_weight * rank_loss)
                        + (variance_loss_weight * variance_loss)
                        + (drug_aux_loss_weight * drug_aux_loss)
                        + (drug_correlation_loss_weight * drug_corr_loss)
                        + (cell_aux_loss_weight * cell_aux_loss)
                        + (target_aux_loss_weight * target_aux_loss)
                    )

                self._optimizer_step(
                    loss=loss,
                    optimizer=optimizer,
                    scaler=scaler,
                    model=model,
                    grad_clip_norm=GRAD_CLIP_NORM,
                )

                batch_losses.append(torch.stack((
                    loss, huber_loss, rank_loss, variance_loss, drug_aux_loss,
                    drug_corr_loss, cell_aux_loss, target_aux_loss,
                )).detach())
                train_preds_list.append(predictions.detach())
                train_targets_list.append(batch["response"])

            train_metrics, train_mse = self._compute_train_epoch_metrics(
                train_preds_list, train_targets_list
            )
            (
                train_loss, train_huber, train_rank, train_variance, train_drug_aux,
                train_drug_corr, train_cell_aux, train_target_aux,
            ) = torch.stack(batch_losses).cpu().double().mean(dim=0).tolist()

            val_loss, val_metrics = (
                self._evaluate(model, val_loader, criterion_eval)
                if validate
                else (float("nan"), {})
            )

            if swa_enabled and epoch >= swa_start_epoch:
                swa_model.update_parameters(model)
                for group in optimizer.param_groups:
                    if "swa_lr" not in group:
                        group["swa_lr"] = swa_lr
                swa_scheduler.step()
                swa_n_averaged += 1
                swa_last_epoch = epoch
            else:
                scheduler.step()

            elapsed = time.time() - start_time
            val_mse = float(val_metrics.get("mse", float("nan")))
            if validate:
                logging.info(
                    "[Fold %d | Epoch %d/%d] Time: %.1fs | LR: %.2e | "
                    "Train {Loss: %.4f, MSE: %.4f, R2: %.4f, PCC: %.4f} | "
                    "Val {Loss: %.4f, MSE: %.4f, R2: %.4f, PCC: %.4f, RMSE: %.4f, Per-cell SCC: %.4f}",
                    fold_idx,
                    epoch,
                    n_epochs,
                    elapsed,
                    current_lr,
                    train_loss,
                    train_mse,
                    train_metrics["r2"],
                    train_metrics["pcc"],
                    val_loss,
                    val_mse,
                    val_metrics["r2"],
                    val_metrics["pcc"],
                    val_metrics["rmse"],
                    val_metrics.get("per_cell_scc", float("nan")),
                )
            else:
                logging.info(
                    "[Fold %d | Epoch %d/%d] Time: %.1fs | LR: %.2e | "
                    "Train {Loss: %.4f, MSE: %.4f, R2: %.4f, PCC: %.4f}",
                    fold_idx,
                    epoch,
                    n_epochs,
                    elapsed,
                    current_lr,
                    train_loss,
                    train_mse,
                    train_metrics["r2"],
                    train_metrics["pcc"],
                )
            if response_decomposition == "dual_view_additive":
                logging.info(
                    "[Fold %d | Epoch %d/%d] Decomposition(%s) {DrugAux: %.4f, "
                    "DrugCorr: %.4f, CellAux: %.4f}",
                    fold_idx,
                    epoch,
                    n_epochs,
                    response_decomposition,
                    train_drug_aux,
                    train_drug_corr,
                    train_cell_aux,
                )

            if comet_logger:
                prefix = f"fold_{fold_idx}"
                metrics_payload = {
                    f"{prefix}/train_loss": train_loss,
                    f"{prefix}/train_mse": train_mse,
                    f"{prefix}/train_huber": train_huber,
                    f"{prefix}/train_r2": train_metrics["r2"],
                    f"{prefix}/train_pcc": train_metrics["pcc"],
                    f"{prefix}/lr": current_lr,
                }
                if validate:
                    metrics_payload.update({
                        f"{prefix}/val_loss": val_loss,
                        f"{prefix}/val_mse": val_mse,
                        f"{prefix}/val_r2": val_metrics["r2"],
                        f"{prefix}/val_pcc": val_metrics["pcc"],
                    })
                if use_ranking:
                    metrics_payload[f"{prefix}/train_rank"] = train_rank
                if variance_loss_weight > 0.0:
                    metrics_payload[f"{prefix}/train_variance_loss"] = train_variance
                if response_decomposition == "dual_view_additive":
                    metrics_payload[f"{prefix}/train_drug_aux"] = train_drug_aux
                    metrics_payload[f"{prefix}/train_drug_corr"] = train_drug_corr
                    metrics_payload[f"{prefix}/train_cell_aux"] = train_cell_aux
                if target_aux_enabled:
                    metrics_payload[f"{prefix}/train_target_aux"] = train_target_aux
                comet_logger.log_metrics(metrics_payload, epoch=epoch)

            if not validate:
                last_epoch = epoch
                continue

            monitor_score, improved = self._update_best_checkpoint(
                monitor_metric=monitor_metric,
                monitor_mode=monitor_mode,
                val_loss=float(val_loss),
                val_metrics=val_metrics,
                best_state=best_state,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                checkpoint_path=checkpoint_path,
            )
            if improved:
                self._log_best_model_saved(monitor_metric, best_state)

            self._update_selection_checkpoints(
                val_metrics=val_metrics,
                val_loss=float(val_loss),
                epoch=epoch,
                model=model,
                checkpoint_path=checkpoint_path,
                state=selection_state,
            )

            if early_stopping(monitor_score, epoch):
                self._log_early_stopping(epoch, early_stopping, monitor_metric)
                break

        if not validate:
            self._save_last_epoch_checkpoint(
                model=model,
                checkpoint_path=checkpoint_path,
                epoch=last_epoch,
            )

        if swa_enabled and swa_model is not None and swa_n_averaged > 0:
            logging.info(
                "Finalizing SWA: %d snapshots averaged, updating batch-norm statistics …",
                swa_n_averaged,
            )
            try:
                self._update_bn_for_swa(train_loader, swa_model)
            except Exception as exc:
                logging.warning("SWA BN update failed (non-fatal): %s", exc)

            swa_state = swa_model.module.state_dict()
            self._save_swa_checkpoint(
                model_state_dict=swa_state,
                checkpoint_path=swa_checkpoint_path,
                swa_n_averaged=swa_n_averaged,
                swa_start_epoch=swa_start_epoch,
                swa_last_epoch=swa_last_epoch,
                source_checkpoint_path=checkpoint_path,
            )
            logging.info(
                "SWA-averaged weights saved to separate checkpoint: %s",
                swa_checkpoint_path,
            )
        elif swa_enabled and swa_n_averaged == 0:
            logging.info(
                "SWA was enabled but training ended before epoch %d; "
                "best checkpoint kept unchanged.",
                swa_start_epoch,
            )

        summary: dict[str, float | str] = (
            self._best_state_to_summary(monitor_metric, best_state)
            if validate
            else {"final_epoch": int(last_epoch), "model_selection": LAST_EPOCH_SELECTION}
        )
        summary["swa_checkpoint_path"] = (
            swa_checkpoint_path if swa_enabled and swa_n_averaged > 0 else ""
        )
        summary["swa_n_averaged"] = int(swa_n_averaged)
        return summary
