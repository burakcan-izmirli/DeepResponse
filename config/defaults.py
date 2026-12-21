"""Default config for the DeepResponse CLI."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DefaultConfig:
    use_comet: bool = True
    use_amp: bool = True
    random_state: int = 42
    epochs: int = 100

    data_source: str = "depmap"
    evaluation_source: Optional[str] = None
    split_type: str = "random"
    split_order: str = "shuffle"
    n_splits: int = 5
    training_mode: str = "standard"

    trainable_encoder_layers: int = 12
    encoder_pooling: str = "mean"
    cell_embed_dim: int = 256
    latent_dim: int = 128
    rank_dim: int = 64
    hidden_dim: int = 1024
    dropout: float = 0.15
    force_cell_blind: bool = False
    fusion_type: str = "film_bilinear"
    drug_representation_mode: str = "selformer"
    graph_encoder_type: str = "gine"
    graph_hidden_dim: int = 256
    graph_num_layers: int = 5
    graph_dropout: float = 0.15
    view_fusion: str = "concat"
    view_dropout: float = 0.10
    modality_dropout_drug: float = 0.0
    modality_dropout_cell: float = 0.0
    modality_dropout_schedule: str = "warmup_decay"
    modality_dropout_final_scale: float = 0.25
    bounded_output: str = "none"
    bounded_output_mode: str = "train_stats_fixed"
    bounded_output_center: float = 0.0
    bounded_output_scale: float = 10.0
    bounded_output_tau: float = 1.0
    bounded_output_std_factor: float = 3.0
    bounded_output_min_scale: float = 1.0

    batch_size: int = 64
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    patience: int = 20
    ranking_weight: float = 0.0
    variance_loss_weight: float = 0.0
    variance_loss_min_ratio: float = 0.80
    response_decomposition: str = "none"
    drug_aux_loss_weight: float = 0.0
    drug_correlation_loss_weight: float = 0.0
    cell_aux_loss_weight: float = 0.0
    checkpoint_metric: str = "val_loss"
    hard_validation: bool = False
    ood_weighting: bool = True
    residual_target: bool = False
    ranking_group_mode: str = "auto"

    unfreeze_epoch: int = -1
    unfreeze_layers: int = 12
    unfreeze_lr_factor: float = 0.1

    swa_start_pct: float = 0.5
    swa_lr: float = 1e-5

    drug_mean_shrinkage: Optional[bool] = None

    omics_mask: str = "1,1,1,1"

    pretrained_model: Optional[str] = None
    finetune_scope: str = "head"
    data_dir: Optional[str] = None
    export_model: Optional[str] = None

    warm_restarts_t0: int = 10
    warm_restarts_t_mult: int = 2

    use_pathway_input: bool = False
    pathway_projection_dim: int = 32
    use_target_aux_loss: bool = False
    target_aux_loss_weight: float = 0.0
    target_aux_pos_weight: float = 5.0
