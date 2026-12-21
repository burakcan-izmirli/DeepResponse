"""Pretrained model directory shared by inference and fine-tuning."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn

from config.constants import DIR_PRETRAINED_SELFORMER, SELFIES_DRUG_MODES
from src.models.model_factory import create_model

logger = logging.getLogger(__name__)

MODEL_FORMAT_VERSION = 1
MODEL_FILENAME = "model.pt"
TOKENIZER_DIRNAME = "selformer_tokenizer"
TOKENIZER_FILES = (
    "config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


ARCHITECTURE_CONFIG_KEYS = {
    "hidden_dim": "hidden_dim",
    "cell_embed_dim": "cell_embed_dim",
    "trainable_layers": "trainable_encoder_layers",
    "pooling": "encoder_pooling",
    "latent_dim": "latent_dim",
    "rank_dim": "rank_dim",
    "dropout": "dropout",
    "force_cell_blind": "force_cell_blind",
    "fusion_type": "fusion_type",
    "drug_representation_mode": "drug_representation_mode",
    "graph_encoder_type": "graph_encoder_type",
    "graph_hidden_dim": "graph_hidden_dim",
    "graph_num_layers": "graph_num_layers",
    "graph_dropout": "graph_dropout",
    "view_fusion": "view_fusion",
    "view_dropout": "view_dropout",
    "modality_dropout_drug": "modality_dropout_drug",
    "modality_dropout_cell": "modality_dropout_cell",
    "modality_dropout_schedule": "modality_dropout_schedule",
    "modality_dropout_final_scale": "modality_dropout_final_scale",
    "bounded_output": "bounded_output",
    "output_center": "bounded_output_center",
    "output_scale": "bounded_output_scale",
    "output_tau": "bounded_output_tau",
    "response_decomposition": "response_decomposition",
    "use_pathway_input": "use_pathway_input",
    "pathway_projection_dim": "pathway_projection_dim",
    "use_target_aux_loss": "use_target_aux_loss",
}


def architecture_config_overrides(architecture: dict) -> dict:
    """Map a pretrained architecture onto the configuration names the training loop reads."""
    return {
        config_name: architecture[architecture_key]
        for architecture_key, config_name in ARCHITECTURE_CONFIG_KEYS.items()
        if architecture_key in architecture
    }


@dataclass
class PretrainedModel:
    """Everything needed to rebuild a trained model without the training data or logs."""

    architecture: dict
    gene_axis: list[str]
    omics_mask: list[float]
    cell_feature_mean: np.ndarray
    cell_feature_std: np.ndarray
    target_transform: str
    target_mean: float
    drug_mean_shrinkage: dict
    provenance: dict
    state_dict: dict
    directory: Path
    tokenizer_dir: Path | None


def _requires_tokenizer(architecture: dict) -> bool:
    """Report whether the architecture contains the SELFormer sequence view."""
    return str(architecture.get("drug_representation_mode", "selformer")) in SELFIES_DRUG_MODES


def validate_export_directory(path: Path | str) -> None:
    """Reject destinations that could overwrite a model or unrelated files."""
    path = Path(path)
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise ValueError(f"--export_model requires a new or empty directory, got {path}.")


def save_pretrained_model(
    output_dir: Path | str,
    *,
    state_dict: dict,
    architecture: dict,
    gene_axis: list[str],
    omics_mask: list[float],
    cell_feature_mean: np.ndarray,
    cell_feature_std: np.ndarray,
    target_transform: str = "none",
    target_mean: float = 0.0,
    drug_mean_shrinkage: dict | None = None,
    provenance: dict | None = None,
    selformer_source: Path | str = DIR_PRETRAINED_SELFORMER,
) -> Path:
    """Write a model directory that inference and fine-tuning can load on their own."""
    if bool(architecture.get("use_pathway_input", False)):
        raise ValueError(
            "Models trained with use_pathway_input=True cannot be saved as a pretrained model, "
            "because prediction for a new compound has no pathway vector."
        )
    mean = np.asarray(cell_feature_mean, dtype=np.float32)
    std = np.asarray(cell_feature_std, dtype=np.float32)
    if mean.shape != std.shape or mean.ndim != 2:
        raise ValueError(
            f"Cell feature statistics must share one (channels, genes) shape, got {mean.shape} "
            f"and {std.shape}."
        )
    if mean.shape[1] != len(gene_axis):
        raise ValueError(
            f"The statistics cover {mean.shape[1]} genes but the gene axis has {len(gene_axis)}."
        )

    output_dir = Path(output_dir)
    validate_export_directory(output_dir)
    payload = {
        "format_version": MODEL_FORMAT_VERSION,
        "model_state_dict": {key: value.cpu() for key, value in state_dict.items()},
        "architecture": dict(architecture),
        "gene_axis": [str(gene) for gene in gene_axis],
        "omics_mask": [float(value) for value in omics_mask],
        "cell_feature_mean": mean,
        "cell_feature_std": std,
        "target_transform": str(target_transform),
        "target_mean": float(target_mean),
        "drug_mean_shrinkage": dict(drug_mean_shrinkage or {}),
        "provenance": dict(provenance or {}),
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "model"
        staged.mkdir()
        if _requires_tokenizer(architecture):
            source = Path(selformer_source)
            if not (source / "config.json").is_file():
                raise FileNotFoundError(
                    f"{source} has no config.json, so the SELFormer tokenizer cannot be published."
                )
            tokenizer_dir = staged / TOKENIZER_DIRNAME
            tokenizer_dir.mkdir()
            for name in TOKENIZER_FILES:
                if (source / name).is_file():
                    shutil.copyfile(source / name, tokenizer_dir / name)
        torch.save(payload, staged / MODEL_FILENAME)
        staged.rename(output_dir)
    logger.info("Saved pretrained model to %s", output_dir)
    return output_dir


def load_pretrained_model(path: Path | str) -> PretrainedModel:
    """Read a pretrained model directory, or the model file inside one."""
    path = Path(path)
    directory = path.parent if path.is_file() else path
    model_path = path if path.is_file() else path / MODEL_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(f"No pretrained model at {model_path}")

    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    version = int(payload.get("format_version", 0))
    if version != MODEL_FORMAT_VERSION:
        raise ValueError(
            f"{model_path} has model format version {version}; this code reads version "
            f"{MODEL_FORMAT_VERSION}."
        )
    architecture = dict(payload["architecture"])
    tokenizer_dir = directory / TOKENIZER_DIRNAME
    if _requires_tokenizer(architecture) and not (tokenizer_dir / "config.json").exists():
        raise FileNotFoundError(
            f"{tokenizer_dir} has no SELFormer tokenizer, which this model's drug encoder needs."
        )

    return PretrainedModel(
        architecture=architecture,
        gene_axis=[str(gene) for gene in payload["gene_axis"]],
        omics_mask=[float(value) for value in payload["omics_mask"]],
        cell_feature_mean=np.asarray(payload["cell_feature_mean"], dtype=np.float32),
        cell_feature_std=np.asarray(payload["cell_feature_std"], dtype=np.float32),
        target_transform=str(payload.get("target_transform", "none")),
        target_mean=float(payload.get("target_mean", 0.0)),
        drug_mean_shrinkage=dict(payload.get("drug_mean_shrinkage") or {}),
        provenance=dict(payload.get("provenance", {})),
        state_dict=payload["model_state_dict"],
        directory=directory,
        tokenizer_dir=tokenizer_dir if _requires_tokenizer(architecture) else None,
    )


def build_pretrained_model(pretrained: PretrainedModel, device: str) -> nn.Module:
    """Rebuild a pretrained model's architecture and load its weights."""
    model = create_model(
        **pretrained.architecture,
        device=device,
        selformer_path=pretrained.tokenizer_dir,
        load_selformer_weights=False,
    )
    model.load_state_dict(pretrained.state_dict, strict=True)
    model.eval()
    logger.info(
        "Loaded pretrained model: %s genes, drug encoder %s",
        len(pretrained.gene_axis),
        pretrained.architecture.get("drug_representation_mode"),
    )
    return model
