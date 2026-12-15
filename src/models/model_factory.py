"""Factory functions for creating model components."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from config.constants import (
    DIR_PRETRAINED_SELFORMER,
    DRUG_REPRESENTATION_MODES,
    ENCODER_POOLING_CHOICES,
    GRAPH_ENCODER_TYPES,
    PATHWAY_TARGET_FEATURES_FILENAME,
    PROJECT_ROOT,
    VIEW_FUSION_TYPES,
)
from src.models.encoders import (
    CellLineEncoder,
    DrugEncoder,
    DualViewGraphDrugEncoder,
    GraphOnlyDrugEncoder,
)
from src.models.drug_response_model import DrugResponseModel


def resolve_pathway_target_dims(data_source: str) -> tuple[int, int]:
    """Read pathway/target vocab sizes from the processed npz. (0, 0) if absent."""
    npz_path = (
        PROJECT_ROOT
        / "dataset_creator"
        / str(data_source)
        / "processed"
        / PATHWAY_TARGET_FEATURES_FILENAME
    )
    if not Path(npz_path).exists():
        logging.warning(
            "Pathway/target features file not found at %s; "
            "pathway input and target aux loss will be disabled.",
            npz_path,
        )
        return 0, 0
    with np.load(npz_path, allow_pickle=True) as npz:
        pathway_dim = (
            int(len(npz["__pathway_vocab__"]))
            if "__pathway_vocab__" in npz.files
            else 0
        )
        target_dim = (
            int(len(npz["__target_vocab__"]))
            if "__target_vocab__" in npz.files
            else 0
        )
    return pathway_dim, target_dim


def create_drug_encoder(
    trainable_layers: int = 0,
    pooling: str = "mean",
    drug_representation_mode: str = "selformer",
    graph_encoder_type: str = "gine",
    graph_hidden_dim: int = 256,
    graph_num_layers: int = 5,
    graph_dropout: float = 0.15,
    view_fusion: str = "concat",
    view_dropout: float = 0.10,
    selformer_path: Path | str | None = None,
    load_selformer_weights: bool = True,
) -> DrugEncoder | DualViewGraphDrugEncoder | GraphOnlyDrugEncoder:
    """Create drug encoder."""
    if pooling not in ENCODER_POOLING_CHOICES:
        raise ValueError(f"Unknown pooling: {pooling}. Allowed: {sorted(ENCODER_POOLING_CHOICES)}")
    mode = str(drug_representation_mode or "selformer").lower()
    if mode not in DRUG_REPRESENTATION_MODES:
        raise ValueError(
            f"Unknown drug_representation_mode: {drug_representation_mode}. "
            f"Allowed: {sorted(DRUG_REPRESENTATION_MODES)}"
        )
    if graph_encoder_type not in GRAPH_ENCODER_TYPES:
        raise ValueError(
            f"Unknown graph_encoder_type: {graph_encoder_type}. "
            f"Allowed: {sorted(GRAPH_ENCODER_TYPES)}"
        )
    if view_fusion not in VIEW_FUSION_TYPES:
        raise ValueError(
            f"Unknown view_fusion: {view_fusion}. "
            f"Allowed: {sorted(VIEW_FUSION_TYPES)}"
        )

    logging.info(
        "Creating drug encoder: mode=%s, trainable_layers=%s, pooling=%s",
        mode,
        trainable_layers,
        pooling,
    )
    if mode == "graph_only":
        return GraphOnlyDrugEncoder(
            graph_encoder_type=graph_encoder_type,
            graph_hidden_dim=graph_hidden_dim,
            graph_num_layers=graph_num_layers,
            graph_dropout=graph_dropout,
        )

    selformer = DrugEncoder(
        model_path=str(selformer_path or DIR_PRETRAINED_SELFORMER),
        pooling=pooling,
        trainable_layers=trainable_layers,
        load_pretrained_weights=load_selformer_weights,
    )
    if mode == "selformer":
        return selformer

    return DualViewGraphDrugEncoder(
        selformer_encoder=selformer,
        graph_encoder_type=graph_encoder_type,
        graph_hidden_dim=graph_hidden_dim,
        graph_num_layers=graph_num_layers,
        graph_dropout=graph_dropout,
        view_fusion=view_fusion,
        view_dropout=view_dropout,
    )


def create_cell_encoder(
    cell_input_shape: tuple,
    embed_dim: int = 256,
    dropout: float = 0.2,
) -> CellLineEncoder:
    """Create cell encoder."""
    in_channels, n_genes = cell_input_shape
    logging.info("Creating cell encoder: in_channels=%s, n_genes=%s, embed_dim=%s", in_channels, n_genes, embed_dim)
    return CellLineEncoder(
        n_genes=n_genes,
        in_channels=in_channels,
        embed_dim=embed_dim,
        dropout=dropout,
    )


def create_model(
    cell_input_shape: tuple,
    device: str,
    hidden_dim: int = 1024,
    cell_embed_dim: int = 256,
    trainable_layers: int = 0,
    pooling: str = "mean",
    latent_dim: int = 512,
    rank_dim: int = 128,
    dropout: float = 0.25,
    force_cell_blind: bool = False,
    fusion_type: str = "concat",
    drug_representation_mode: str = "selformer",
    graph_encoder_type: str = "gine",
    graph_hidden_dim: int = 256,
    graph_num_layers: int = 5,
    graph_dropout: float = 0.15,
    view_fusion: str = "concat",
    view_dropout: float = 0.10,
    modality_dropout_drug: float = 0.0,
    modality_dropout_cell: float = 0.0,
    modality_dropout_schedule: str = "warmup_decay",
    modality_dropout_final_scale: float = 0.25,
    bounded_output: str = "none",
    output_center: float = 0.0,
    output_scale: float = 10.0,
    output_tau: float = 1.0,
    response_decomposition: str = "none",
    use_pathway_input: bool = False,
    pathway_input_dim: int = 0,
    pathway_projection_dim: int = 32,
    use_target_aux_loss: bool = False,
    target_aux_dim: int = 0,
    selformer_path: Path | str | None = None,
    load_selformer_weights: bool = True,
) -> DrugResponseModel:
    """Create drug response model."""
    logging.info(
        "Creating drug response model: fusion=%s, hidden=%s, latent=%s, rank=%s, "
        "dropout=%.2f, device=%s",
        fusion_type, hidden_dim, latent_dim, rank_dim, dropout, device,
    )

    drug_encoder = create_drug_encoder(
        trainable_layers=trainable_layers,
        pooling=pooling,
        drug_representation_mode=drug_representation_mode,
        graph_encoder_type=graph_encoder_type,
        graph_hidden_dim=graph_hidden_dim,
        graph_num_layers=graph_num_layers,
        graph_dropout=graph_dropout,
        view_fusion=view_fusion,
        view_dropout=view_dropout,
        selformer_path=selformer_path,
        load_selformer_weights=load_selformer_weights,
    )
    cell_encoder = create_cell_encoder(
        cell_input_shape=cell_input_shape,
        embed_dim=cell_embed_dim,
        dropout=dropout,
    )

    model = DrugResponseModel(
        drug_encoder=drug_encoder,
        cell_encoder=cell_encoder,
        latent_dim=latent_dim,
        rank_dim=rank_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        force_cell_blind=force_cell_blind,
        fusion_type=fusion_type,
        modality_dropout_drug=modality_dropout_drug,
        modality_dropout_cell=modality_dropout_cell,
        modality_dropout_schedule=modality_dropout_schedule,
        modality_dropout_final_scale=modality_dropout_final_scale,
        bounded_output=bounded_output,
        output_center=output_center,
        output_scale=output_scale,
        output_tau=output_tau,
        response_decomposition=response_decomposition,
        use_pathway_input=use_pathway_input,
        pathway_input_dim=pathway_input_dim,
        pathway_projection_dim=pathway_projection_dim,
        use_target_aux_loss=use_target_aux_loss,
        target_aux_dim=target_aux_dim,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("Model created: %s total params, %s trainable", f"{total_params:,}", f"{trainable_params:,}")
    return model


def model_kwargs_from_config(config, cell_input_shape: tuple) -> dict:
    """Resolve create_model keyword arguments from a training configuration namespace."""
    def get(name, default=None):
        return getattr(config, name, default)

    use_pathway_input = bool(get("use_pathway_input", False))
    use_target_aux_loss = bool(get("use_target_aux_loss", False))
    if use_pathway_input or use_target_aux_loss:
        pathway_dim, target_dim = resolve_pathway_target_dims(str(get("data_source")))
        pathway_kwargs = {
            "use_pathway_input": use_pathway_input and pathway_dim > 0,
            "pathway_input_dim": pathway_dim,
            "pathway_projection_dim": int(get("pathway_projection_dim", 32)),
            "use_target_aux_loss": use_target_aux_loss and target_dim > 0,
            "target_aux_dim": target_dim,
        }
    else:
        pathway_kwargs = {"use_pathway_input": False, "use_target_aux_loss": False}

    return {
        "cell_input_shape": cell_input_shape,
        "hidden_dim": int(get("hidden_dim")),
        "cell_embed_dim": int(get("cell_embed_dim")),
        "trainable_layers": int(get("trainable_encoder_layers")),
        "pooling": str(get("encoder_pooling")),
        "latent_dim": int(get("latent_dim")),
        "rank_dim": int(get("rank_dim")),
        "dropout": float(get("dropout")),
        "force_cell_blind": bool(get("force_cell_blind", False)),
        "fusion_type": str(get("fusion_type")),
        "drug_representation_mode": str(get("drug_representation_mode")),
        "graph_encoder_type": str(get("graph_encoder_type")),
        "graph_hidden_dim": int(get("graph_hidden_dim")),
        "graph_num_layers": int(get("graph_num_layers")),
        "graph_dropout": float(get("graph_dropout")),
        "view_fusion": str(get("view_fusion")),
        "view_dropout": float(get("view_dropout")),
        "modality_dropout_drug": float(get("modality_dropout_drug", 0.0)),
        "modality_dropout_cell": float(get("modality_dropout_cell", 0.0)),
        "modality_dropout_schedule": str(get("modality_dropout_schedule", "warmup_decay")),
        "modality_dropout_final_scale": float(get("modality_dropout_final_scale", 0.25)),
        "bounded_output": str(get("bounded_output", "none")),
        "output_center": float(get("bounded_output_center", 0.0)),
        "output_scale": float(get("bounded_output_scale", 10.0)),
        "output_tau": float(get("bounded_output_tau", 1.0)),
        "response_decomposition": str(get("response_decomposition", "none")),
        **pathway_kwargs,
    }
