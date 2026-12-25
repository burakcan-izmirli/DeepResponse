"""CLI argument parser for DeepResponse"""

from __future__ import annotations

import argparse
import logging
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path
from typing import Any

from config.defaults import DefaultConfig
from src.dataset.base_dataset_strategy import parse_omics_mask
from config.constants import (
    ALLOWED_CHECKPOINT_METRICS,
    DATA_SOURCES,
    DRUG_MEAN_SHRINKAGE_SPLITS,
    FINETUNE_SCOPES,
    DRUG_REPRESENTATION_MODES,
    ENCODER_POOLING_CHOICES,
    FUSION_TYPES,
    GRAPH_ENCODER_TYPES,
    MODALITY_DROPOUT_SCHEDULES,
    RANKING_GROUP_MODES,
    RESPONSE_DECOMPOSITIONS,
    SPLIT_TYPES,
    TRAINING_MODES,
    VIEW_FUSION_TYPES,
)


def _parse_bool(value: Any) -> bool:
    return str(value).lower() == "true"


def argument_parser() -> argparse.Namespace:
    parser = ArgumentParser(
        formatter_class=ArgumentDefaultsHelpFormatter,
        description="DeepResponse: Large Scale Prediction of Cancer Cell Line Drug Response",
        epilog="For more information, visit: [https://github.com/burakcan-izmirli/DeepResponse](https://github.com/burakcan-izmirli/DeepResponse)",
    )

    defaults = DefaultConfig()

    tracking_group = parser.add_argument_group("Experiment Tracking")
    dataset_group = parser.add_argument_group("Dataset & Splitting")
    training_group = parser.add_argument_group("Training Hyperparameters")
    model_group = parser.add_argument_group("Model Architecture")
    advanced_group = parser.add_argument_group("Advanced Techniques")
    finetune_group = parser.add_argument_group("Fine-tuning")

    tracking_group.add_argument(
        "-uc",
        "--use_comet",
        default=defaults.use_comet,
        type=_parse_bool,
        help="Whether to use Comet ML for experiment tracking",
    )

    dataset_group.add_argument(
        "-ds",
        "--data_source",
        default=defaults.data_source,
        type=str,
        choices=sorted(DATA_SOURCES),
        help="Primary data source for training",
    )
    dataset_group.add_argument(
        "--split_order",
        default=defaults.split_order,
        type=str,
        choices=["shuffle", "canonical"],
        help="Row order before fold assignment: shuffle, or canonical (sorted by cell line and drug)",
    )
    dataset_group.add_argument(
        "-es",
        "--evaluation_source",
        default=defaults.evaluation_source,
        type=str,
        choices=sorted(DATA_SOURCES),
        help="Evaluation data source for cross-domain validation",
    )
    dataset_group.add_argument(
        "-st",
        "--split_type",
        default=None,
        type=str,
        choices=sorted(SPLIT_TYPES),
        help="Dataset splitting strategy",
    )
    dataset_group.add_argument(
        "--n_splits",
        default=defaults.n_splits,
        type=int,
        help="Number of folds used for split configuration (>= 1).",
    )
    dataset_group.add_argument(
        "--training_mode",
        default=defaults.training_mode,
        type=str,
        choices=sorted(TRAINING_MODES),
        help="standard: train, validate and test with the chosen split; validation: ~90%% train "
             "and ~10%% validation of the same split, no test set, best validation checkpoint; "
             "full: every eligible sample trains for --epochs with no validation or test set and "
             "the last epoch as the result (both non-standard modes need --n_splits 1)",
    )

    training_group.add_argument(
        "-rs",
        "--random_state",
        "--seed",
        dest="random_state",
        default=defaults.random_state,
        type=int,
        help="Random seed for the data partition (>= 0)",
    )
    training_group.add_argument(
        "--init_seed",
        dest="init_seed",
        default=None,
        type=int,
        help="Seed for weight initialisation and training order (default: --random_state)",
    )
    training_group.add_argument(
        "-bs",
        "--batch_size",
        default=defaults.batch_size,
        type=int,
        help="Training batch size (> 0)",
    )
    training_group.add_argument(
        "-e",
        "--epochs",
        dest="epochs",
        default=defaults.epochs,
        type=int,
        help="Total number of training epochs (> 0)",
    )
    training_group.add_argument(
        "-lr",
        "--learning_rate",
        default=defaults.learning_rate,
        type=float,
        help="Optimizer learning rate (> 0)",
    )
    training_group.add_argument(
        "--weight_decay",
        default=defaults.weight_decay,
        type=float,
        help="Weight decay coefficient (>= 0)",
    )
    training_group.add_argument(
        "--patience",
        default=defaults.patience,
        type=int,
        help="Early stopping patience in epochs (> 0)",
    )
    training_group.add_argument(
        "--ranking_weight",
        default=defaults.ranking_weight,
        type=float,
        help="Weight of pairwise ranking auxiliary loss (>= 0)",
    )
    training_group.add_argument(
        "--variance_loss_weight",
        default=defaults.variance_loss_weight,
        type=float,
        help="Weight of prediction-variance anti-collapse loss (>= 0)",
    )
    training_group.add_argument(
        "--variance_loss_min_ratio",
        default=defaults.variance_loss_min_ratio,
        type=float,
        help="Minimum prediction/target std ratio encouraged by variance loss (> 0)",
    )
    training_group.add_argument(
        "--drug_aux_loss_weight",
        default=defaults.drug_aux_loss_weight,
        type=float,
        help="Weight of drug main-effect auxiliary loss (>= 0)",
    )
    training_group.add_argument(
        "--drug_correlation_loss_weight",
        default=defaults.drug_correlation_loss_weight,
        type=float,
        help="Weight of drug marginal Pearson auxiliary loss (>= 0)",
    )
    training_group.add_argument(
        "--cell_aux_loss_weight",
        default=defaults.cell_aux_loss_weight,
        type=float,
        help="Weight of cell main-effect auxiliary loss (>= 0)",
    )
    training_group.add_argument(
        "--use_pathway_input",
        default=defaults.use_pathway_input,
        type=_parse_bool,
        help=(
            "Concatenate a projected drug-target-pathway one-hot onto the "
            "structural drug embedding before fusion (leakage-safe metadata)"
        ),
    )
    training_group.add_argument(
        "--pathway_projection_dim",
        default=defaults.pathway_projection_dim,
        type=int,
        help="Output dim of the pathway one-hot projection MLP (> 0)",
    )
    training_group.add_argument(
        "--use_target_aux_loss",
        default=defaults.use_target_aux_loss,
        type=_parse_bool,
        help=(
            "Add an auxiliary multi-label head that predicts the drug-target "
            "multi-hot from the structural embedding (supervision only, no "
            "inference-time shortcut)"
        ),
    )
    training_group.add_argument(
        "--target_aux_loss_weight",
        default=defaults.target_aux_loss_weight,
        type=float,
        help="Weight of the drug-target auxiliary BCE loss (>= 0)",
    )
    training_group.add_argument(
        "--target_aux_pos_weight",
        default=defaults.target_aux_pos_weight,
        type=float,
        help="Positive-class weight for the sparse drug-target BCE loss (> 0)",
    )

    model_group.add_argument(
        "-stl",
        "--trainable_encoder_layers",
        default=defaults.trainable_encoder_layers,
        type=int,
        help=(
            "Number of trainable layers in the drug encoder "
            "(-1 for all, 0 for frozen, >0 for specific count)"
        ),
    )
    model_group.add_argument(
        "--encoder_pooling",
        default=defaults.encoder_pooling,
        type=str,
        choices=sorted(ENCODER_POOLING_CHOICES),
        help="Pooling strategy for encoder embeddings",
    )
    model_group.add_argument(
        "--cell_embed_dim",
        default=defaults.cell_embed_dim,
        type=int,
        help="Cell encoder embedding dimension",
    )
    model_group.add_argument(
        "--latent_dim",
        default=defaults.latent_dim,
        type=int,
        help="Latent dimension in factorized response head",
    )
    model_group.add_argument(
        "--rank_dim",
        default=defaults.rank_dim,
        type=int,
        help="Rank dimension in factorized bilinear interaction",
    )
    model_group.add_argument(
        "--hidden_dim",
        default=defaults.hidden_dim,
        type=int,
        help="Hidden dimension in response MLP",
    )
    model_group.add_argument(
        "--dropout",
        default=defaults.dropout,
        type=float,
        help="Dropout rate for model head and cell encoder",
    )
    model_group.add_argument(
        "--force_cell_blind",
        default=defaults.force_cell_blind,
        type=_parse_bool,
        help="Zero-out cell embeddings before fusion to run a cell-blind control experiment",
    )
    model_group.add_argument(
        "--fusion_type",
        default=defaults.fusion_type,
        type=str,
        choices=sorted(FUSION_TYPES),
        help="Fusion head type for combining drug and cell embeddings",
    )
    model_group.add_argument(
        "--drug_representation_mode",
        default=defaults.drug_representation_mode,
        type=str,
        choices=sorted(DRUG_REPRESENTATION_MODES),
        help="Drug tower representation mode",
    )
    model_group.add_argument(
        "--graph_encoder_type",
        default=defaults.graph_encoder_type,
        type=str,
        choices=sorted(GRAPH_ENCODER_TYPES),
        help="Graph encoder used by dual_view_graph",
    )
    model_group.add_argument(
        "--graph_hidden_dim",
        default=defaults.graph_hidden_dim,
        type=int,
        help="Hidden dimension for the dual-view graph encoder (> 0)",
    )
    model_group.add_argument(
        "--graph_num_layers",
        default=defaults.graph_num_layers,
        type=int,
        help="Number of graph message-passing layers for dual_view_graph (> 0)",
    )
    model_group.add_argument(
        "--graph_dropout",
        default=defaults.graph_dropout,
        type=float,
        help="Dropout rate inside the dual-view graph encoder",
    )
    model_group.add_argument(
        "--view_fusion",
        default=defaults.view_fusion,
        type=str,
        choices=sorted(VIEW_FUSION_TYPES),
        help="Fusion mechanism for 1D SELFormer and 2D graph views",
    )
    model_group.add_argument(
        "--view_dropout",
        default=defaults.view_dropout,
        type=float,
        help="Dropout rate inside the dual-view fusion block",
    )
    model_group.add_argument(
        "--response_decomposition",
        default=defaults.response_decomposition,
        type=str,
        choices=sorted(RESPONSE_DECOMPOSITIONS),
        help="Optional response decomposition head used for anti-collapse training",
    )
    advanced_group.add_argument(
        "--modality_dropout_drug",
        default=defaults.modality_dropout_drug,
        type=float,
        help="Training-time dropout probability for drug embeddings",
    )
    advanced_group.add_argument(
        "--modality_dropout_cell",
        default=defaults.modality_dropout_cell,
        type=float,
        help="Training-time dropout probability for cell embeddings",
    )
    advanced_group.add_argument(
        "--modality_dropout_schedule",
        default=defaults.modality_dropout_schedule,
        type=str,
        choices=sorted(MODALITY_DROPOUT_SCHEDULES),
        help="Schedule for modality dropout probabilities over training",
    )
    advanced_group.add_argument(
        "--modality_dropout_final_scale",
        default=defaults.modality_dropout_final_scale,
        type=float,
        help="Final scaling factor for warmup-decay modality dropout schedule",
    )
    advanced_group.add_argument(
        "--omics_mask",
        default=defaults.omics_mask,
        type=str,
        help=(
            "Comma-separated binary mask over the 4 omics channels "
            "(gene_expression, crispr, cnv, methylation). "
            "E.g. '1,0,0,0' keeps only gene expression. Default: '1,1,1,1'."
        ),
    )
    advanced_group.add_argument(
        "--unfreeze_epoch",
        default=defaults.unfreeze_epoch,
        type=int,
        help="Epoch at which to unfreeze top encoder layers (-1 to disable)",
    )
    advanced_group.add_argument(
        "--unfreeze_layers",
        default=defaults.unfreeze_layers,
        type=int,
        help="Number of top encoder layers to unfreeze at unfreeze_epoch",
    )
    advanced_group.add_argument(
        "--unfreeze_lr_factor",
        default=defaults.unfreeze_lr_factor,
        type=float,
        help="Learning rate factor applied to base LR after unfreezing (multiplied)",
    )

    advanced_group.add_argument(
        "--swa_start_pct",
        default=argparse.SUPPRESS,
        type=float,
        help="Fraction of total epochs after which SWA averaging begins; 0 switches it off and 1 "
             "leaves no epoch to average, so it is off there too "
             f"(default: {defaults.swa_start_pct}, or 0 with --training_mode full)",
    )
    advanced_group.add_argument(
        "--drug_mean_shrinkage",
        default=defaults.drug_mean_shrinkage,
        type=_parse_bool,
        help="After training, choose on validation alone how far each fold's predictions are "
             "pulled towards the training mean of their drug, and store the choice for "
             "inference. Scoring and checkpoint selection are unchanged. Left out, it is on "
             f"for {', '.join(sorted(DRUG_MEAN_SHRINKAGE_SPLITS))} and off for the splits that "
             "hold out whole drugs, where there is no training mean to shrink towards",
    )
    advanced_group.add_argument(
        "--swa_lr",
        default=defaults.swa_lr,
        type=float,
        help="Learning rate used by SWA optimizer after averaging starts (> 0)",
    )
    advanced_group.add_argument(
        "--warm_restarts_t0",
        default=defaults.warm_restarts_t0,
        type=int,
        help="Initial restart period (epochs) for CosineAnnealingWarmRestarts (>= 1)",
    )
    advanced_group.add_argument(
        "--warm_restarts_t_mult",
        default=defaults.warm_restarts_t_mult,
        type=int,
        help="Restart period multiplier for CosineAnnealingWarmRestarts (>= 1)",
    )

    advanced_group.add_argument(
        "--checkpoint_metric",
        default=defaults.checkpoint_metric,
        type=str,
        choices=sorted(ALLOWED_CHECKPOINT_METRICS),
        help="Checkpoint selection metric for final evaluation model loading",
    )
    advanced_group.add_argument(
        "--hard_validation",
        default=defaults.hard_validation,
        type=_parse_bool,
        help="Use harder validation split for drug-based stratified strategies",
    )
    advanced_group.add_argument(
        "--ood_weighting",
        default=defaults.ood_weighting,
        type=_parse_bool,
        help="Enable rare-drug + OOD-aware sample weighting during training",
    )
    advanced_group.add_argument(
        "--residual_target",
        default=defaults.residual_target,
        type=_parse_bool,
        help="Train on residual target y-mean(y_train) and restore by +mean(y_train) at inference",
    )
    advanced_group.add_argument(
        "--ranking_group_mode",
        default=defaults.ranking_group_mode,
        type=str,
        choices=sorted(RANKING_GROUP_MODES),
        help="Grouping strategy for pairwise ranking regularization",
    )

    finetune_group.add_argument(
        "--pretrained_model",
        default=defaults.pretrained_model,
        type=str,
        help="Pretrained model directory to fine-tune from; its architecture and normalization "
             "statistics replace the model architecture options",
    )
    finetune_group.add_argument(
        "--finetune_scope",
        default=defaults.finetune_scope,
        type=str,
        choices=sorted(FINETUNE_SCOPES),
        help="Which parts to train when fine-tuning: prediction head only, cell encoder and head, "
             "or every parameter the pretrained model left unfrozen (a backbone pretrained with "
             "trainable_encoder_layers=0 stays frozen)",
    )
    finetune_group.add_argument(
        "--data_dir",
        default=defaults.data_dir,
        type=str,
        help="Directory holding drug_response_features.csv and either cell_line_features.npz "
             "or per-channel omics CSVs (gene_expression.csv, crispr.csv, "
             "copy_number_variation.csv, methylation.csv); defaults to the data source's "
             "processed directory",
    )
    finetune_group.add_argument(
        "--export_model",
        default=defaults.export_model,
        type=str,
        help="Directory to write a pretrained model to after training, for inference and further "
             "fine-tuning",
    )

    args = parser.parse_args()
    _resolve_split_type(parser, args, defaults)
    _validate_parsed_args(parser, args)
    return args


def _resolve_split_type(parser: ArgumentParser, args: argparse.Namespace,
                        defaults: DefaultConfig) -> None:
    """Decide the split type, telling an explicit choice apart from the default."""
    explicit = args.split_type is not None
    if not explicit:
        args.split_type = (
            "cross_domain" if args.evaluation_source else defaults.split_type
        )
        return
    if args.evaluation_source and args.split_type != "cross_domain":
        parser.error(
            f"--evaluation_source {args.evaluation_source} asks for a cross-domain run, but "
            f"--split_type {args.split_type} is an in-domain split. Drop one of the two."
        )


def _resolve_training_mode_defaults(args: argparse.Namespace, defaults: DefaultConfig) -> None:
    """Fill in the options that were not given and whose default follows the run's own setup."""
    if not hasattr(args, "swa_start_pct"):
        args.swa_start_pct = 0.0 if args.training_mode == "full" else defaults.swa_start_pct
        if args.training_mode == "full":
            logging.info("Training mode 'full' has no validation set: SWA averaging is off.")
    requested_shrinkage = args.drug_mean_shrinkage
    if requested_shrinkage is None:
        args.drug_mean_shrinkage = args.split_type in DRUG_MEAN_SHRINKAGE_SPLITS
    if args.training_mode == "full":
        if requested_shrinkage:
            logging.warning(
                "Training mode 'full' holds out no validation rows, and alpha may be chosen on "
                "nothing else, so --drug_mean_shrinkage is off for this run."
            )
        args.drug_mean_shrinkage = False


def _validate_training_mode(parser: ArgumentParser, args: argparse.Namespace) -> None:
    """Reject training mode combinations that have no meaning."""
    if args.training_mode == "standard":
        return
    if args.n_splits > 1:
        parser.error(
            f"--training_mode {args.training_mode} trains one model on a single split, but "
            f"--n_splits is {args.n_splits}; use --n_splits 1."
        )
    if args.split_type == "cross_domain":
        parser.error(
            f"--training_mode {args.training_mode} drops the held-out test set, which is the "
            "only thing a cross_domain run evaluates; use --split_type with an in-domain split."
        )
    if args.training_mode == "full" and 0.0 < args.swa_start_pct < 1.0:
        logging.warning(
            "--training_mode full has no validation set, so the SWA checkpoint requested by "
            "--swa_start_pct %.2f is written beside the last epoch but never selected or exported.",
            args.swa_start_pct,
        )


def _validate_parsed_args(parser: ArgumentParser, args: argparse.Namespace) -> None:
    defaults = DefaultConfig()
    _resolve_training_mode_defaults(args, defaults)
    _validate_training_mode(parser, args)

    if args.learning_rate <= 0:
        parser.error(f"learning_rate must be positive, got: {args.learning_rate}")
    if args.batch_size <= 0:
        parser.error(f"batch_size must be positive, got: {args.batch_size}")
    if args.epochs <= 0:
        parser.error(f"epochs must be positive, got: {args.epochs}")
    if args.random_state < 0:
        parser.error(f"random_state must be non-negative, got: {args.random_state}")
    if args.weight_decay < 0:
        parser.error(f"weight_decay must be non-negative, got: {args.weight_decay}")
    if args.patience <= 0:
        parser.error(f"patience must be positive, got: {args.patience}")
    if args.ranking_weight < 0:
        parser.error(f"ranking_weight must be non-negative, got: {args.ranking_weight}")
    if args.variance_loss_weight < 0:
        parser.error(
            "variance_loss_weight must be non-negative, "
            f"got: {args.variance_loss_weight}"
        )
    if args.variance_loss_min_ratio <= 0:
        parser.error(
            "variance_loss_min_ratio must be positive, "
            f"got: {args.variance_loss_min_ratio}"
        )
    for name in (
        "drug_aux_loss_weight",
        "drug_correlation_loss_weight",
        "cell_aux_loss_weight",
    ):
        value = getattr(args, name)
        if value < 0:
            parser.error(f"{name} must be non-negative, got: {value}")
    if not (0.0 <= args.dropout < 1.0):
        parser.error(f"dropout must be in [0.0, 1.0), got: {args.dropout}")
    if not (0.0 <= args.modality_dropout_drug < 1.0):
        parser.error(
            "modality_dropout_drug must be in [0.0, 1.0), "
            f"got: {args.modality_dropout_drug}"
        )
    if not (0.0 <= args.modality_dropout_cell < 1.0):
        parser.error(
            "modality_dropout_cell must be in [0.0, 1.0), "
            f"got: {args.modality_dropout_cell}"
        )
    if not (0.0 < args.modality_dropout_final_scale <= 1.0):
        parser.error(
            "modality_dropout_final_scale must be in (0.0, 1.0], "
            f"got: {args.modality_dropout_final_scale}"
        )

    try:
        parse_omics_mask(args.omics_mask)
    except ValueError as exc:
        parser.error(f"--omics_mask: {exc}")

    if args.n_splits <= 0:
        parser.error(f"n_splits must be positive, got: {args.n_splits}")
    if args.trainable_encoder_layers < -1:
        parser.error(
            "trainable_encoder_layers must be >= -1 "
            f"(got: {args.trainable_encoder_layers})"
        )
    if args.graph_hidden_dim <= 0:
        parser.error(f"graph_hidden_dim must be positive, got: {args.graph_hidden_dim}")
    if args.graph_num_layers <= 0:
        parser.error(f"graph_num_layers must be positive, got: {args.graph_num_layers}")
    if not (0.0 <= args.graph_dropout < 1.0):
        parser.error(f"graph_dropout must be in [0.0, 1.0), got: {args.graph_dropout}")
    if not (0.0 <= args.view_dropout < 1.0):
        parser.error(f"view_dropout must be in [0.0, 1.0), got: {args.view_dropout}")
    if args.pathway_projection_dim <= 0:
        parser.error(
            "pathway_projection_dim must be positive, "
            f"got: {args.pathway_projection_dim}"
        )
    if args.target_aux_loss_weight < 0:
        parser.error(
            "target_aux_loss_weight must be >= 0, "
            f"got: {args.target_aux_loss_weight}"
        )
    if args.target_aux_pos_weight <= 0:
        parser.error(
            "target_aux_pos_weight must be > 0, "
            f"got: {args.target_aux_pos_weight}"
        )
    if args.use_target_aux_loss and args.target_aux_loss_weight <= 0:
        parser.error(
            "use_target_aux_loss=True requires target_aux_loss_weight > 0."
        )

    if args.unfreeze_epoch != -1 and not 1 <= args.unfreeze_epoch < args.epochs:
        parser.error("unfreeze_epoch must be a positive epoch below total epochs or -1 to disable.")
    if args.unfreeze_layers < 0:
        parser.error("unfreeze_layers must be >= 0")
    if args.unfreeze_lr_factor <= 0:
        parser.error("unfreeze_lr_factor must be > 0")

    if not (0.0 <= args.swa_start_pct <= 1.0):
        parser.error(f"swa_start_pct must be in [0.0, 1.0], got: {args.swa_start_pct}")
    if args.swa_start_pct == 1.0:
        logging.warning(
            "swa_start_pct=1.0 would start SWA averaging after the last epoch, so no weights are "
            "averaged and SWA is off."
        )
    if args.swa_lr <= 0:
        parser.error(f"swa_lr must be positive, got: {args.swa_lr}")

    if args.warm_restarts_t0 < 1:
        parser.error(f"warm_restarts_t0 must be >= 1, got: {args.warm_restarts_t0}")
    if args.warm_restarts_t_mult < 1:
        parser.error(f"warm_restarts_t_mult must be >= 1, got: {args.warm_restarts_t_mult}")

    if args.pretrained_model is not None:
        if not Path(args.pretrained_model).exists():
            parser.error(f"pretrained_model not found: {args.pretrained_model}")
        if args.unfreeze_epoch >= 0 and args.finetune_scope != "full":
            parser.error(
                "staged unfreezing applies to the drug encoder, which "
                f"finetune_scope={args.finetune_scope} keeps frozen; use --finetune_scope full "
                "or --unfreeze_epoch -1."
            )
    if args.export_model is not None:
        from src.models.pretrained_model import validate_export_directory

        try:
            validate_export_directory(args.export_model)
        except ValueError as exc:
            parser.error(str(exc))
    if args.export_model is not None and args.n_splits > 1:
        parser.error(
            f"export_model would have to pick one of {args.n_splits} cross-validation "
            "folds; export from a single training run with --n_splits 1."
        )
    if args.data_dir is not None and not Path(args.data_dir).is_dir():
        parser.error(f"data_dir is not a directory: {args.data_dir}")
    if args.data_source == "custom" and args.data_dir is None:
        parser.error("data_source 'custom' requires --data_dir.")

    if args.split_type == "cross_domain" and args.evaluation_source is None:
        parser.error("evaluation_source is required when split_type is 'cross_domain'")
    if args.evaluation_source == args.data_source and args.split_type == "cross_domain":
        parser.error(
            "evaluation_source must be different from data_source for cross_domain split"
        )

    if args.residual_target and args.split_type not in {
        "drug_stratified",
        "drug_cell_stratified",
    }:
        parser.error(
            "residual_target is currently supported only for "
            "drug_stratified and drug_cell_stratified."
        )

    additive_weights = (
        args.drug_aux_loss_weight,
        args.drug_correlation_loss_weight,
        args.cell_aux_loss_weight,
    )
    if args.response_decomposition == "none" and any(weight > 0.0 for weight in additive_weights):
        parser.error(
            "decomposition auxiliary weights require "
            "--response_decomposition dual_view_additive."
        )
    bounded_output = getattr(args, "bounded_output", defaults.bounded_output)
    if args.response_decomposition == "dual_view_additive" and bounded_output != "none":
        parser.error(
            f"response_decomposition={args.response_decomposition} requires bounded_output=none."
        )

    logging.info("Argument validation passed on %s data", args.data_source)
