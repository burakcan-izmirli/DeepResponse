"""Drug response prediction model with configurable fusion and modality dropout."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.heads import FusionHead


class DrugResponseModel(nn.Module):
    """Full drug response prediction model combining drug/cell encoders with fusion head."""

    def __init__(
        self,
        drug_encoder: nn.Module,
        cell_encoder: nn.Module,
        latent_dim: int = 512,
        rank_dim: int = 128,
        hidden_dim: int = 1024,
        dropout: float = 0.25,
        force_cell_blind: bool = False,
        fusion_type: str = "concat",
        modality_dropout_drug: float = 0.0,
        modality_dropout_cell: float = 0.0,
        modality_dropout_schedule: str = "warmup_decay",
        modality_dropout_final_scale: float = 0.25,
        bounded_output: str = "none",
        output_center: float = 0.0,
        output_scale: float = 10.0,
        output_tau: float = 1.0,
        cell_feature_noise_std: float | None = None,
        response_decomposition: str = "none",
        use_pathway_input: bool = False,
        pathway_input_dim: int = 0,
        pathway_projection_dim: int = 32,
        use_target_aux_loss: bool = False,
        target_aux_dim: int = 0,
    ):
        super().__init__()

        self.drug_encoder = drug_encoder
        self.cell_encoder = cell_encoder
        self.force_cell_blind = force_cell_blind
        self.fusion_type = str(fusion_type).lower()
        self.response_decomposition = str(response_decomposition or "none").lower()
        if self.response_decomposition not in {"none", "dual_view_additive"}:
            raise ValueError(
                "response_decomposition must be 'none' or 'dual_view_additive', "
                f"got: {response_decomposition!r}"
            )
        if self.response_decomposition == "dual_view_additive" and bounded_output != "none":
            raise ValueError(
                f"{self.response_decomposition} response decomposition requires "
                "bounded_output='none'."
            )

        self.modality_dropout_drug = max(0.0, float(modality_dropout_drug))
        self.modality_dropout_cell = max(0.0, float(modality_dropout_cell))
        self.modality_dropout_schedule = str(modality_dropout_schedule)
        self.modality_dropout_final_scale = float(modality_dropout_final_scale)
        self.current_epoch = 1
        self.total_epochs = 1

        drug_dim = drug_encoder.embed_dim
        cell_dim = cell_encoder.embed_dim

        self.use_pathway_input = bool(use_pathway_input) and int(pathway_input_dim) > 0
        self.use_target_aux_loss = bool(use_target_aux_loss) and int(target_aux_dim) > 0

        if self.use_pathway_input:
            pathway_projection_dim = max(1, int(pathway_projection_dim))
            self.pathway_projection = nn.Sequential(
                nn.Linear(int(pathway_input_dim), pathway_projection_dim),
                nn.GELU(),
                nn.LayerNorm(pathway_projection_dim),
            )
            fusion_drug_dim = drug_dim + pathway_projection_dim
        else:
            self.pathway_projection = None
            fusion_drug_dim = drug_dim

        if self.use_target_aux_loss:
            aux_hidden = max(64, min(512, hidden_dim // 2))
            self.target_aux_head = nn.Sequential(
                nn.Linear(drug_dim, aux_hidden),
                nn.GELU(),
                nn.LayerNorm(aux_hidden),
                nn.Dropout(dropout * 0.5),
                nn.Linear(aux_hidden, int(target_aux_dim)),
            )
        else:
            self.target_aux_head = None

        if cell_feature_noise_std is None:
            cell_feature_noise_std = (
                0.0 if self.fusion_type == "xattn_dcn_residual" else 0.01
            )
        self.cell_feature_noise_std = max(0.0, float(cell_feature_noise_std))

        self.head = FusionHead(
            drug_dim=fusion_drug_dim,
            cell_dim=cell_dim,
            latent_dim=latent_dim,
            rank_dim=rank_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            fusion_type=self.fusion_type,
            bounded_output=bounded_output,
            output_center=output_center,
            output_scale=output_scale,
            output_tau=output_tau,
        )
        self.register_buffer(
            "_additive_global_mean",
            torch.tensor(0.0, dtype=torch.float32),
        )
        if self.response_decomposition == "dual_view_additive":
            effect_hidden = max(16, min(256, hidden_dim // 4))
            self.drug_effect_head = nn.Sequential(
                nn.Linear(drug_dim, effect_hidden),
                nn.LayerNorm(effect_hidden),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(effect_hidden, 1),
            )
            self.cell_effect_head = nn.Sequential(
                nn.Linear(cell_dim, effect_hidden),
                nn.LayerNorm(effect_hidden),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(effect_hidden, 1),
            )
        else:
            self.drug_effect_head = None
            self.cell_effect_head = None

    def set_training_progress(self, epoch: int, total_epochs: int) -> None:
        self.current_epoch = max(1, int(epoch))
        self.total_epochs = max(1, int(total_epochs))

    def set_output_bounds(self, center: float, scale: float, tau: float) -> None:
        self.head.set_output_bounds(center=center, scale=scale, tau=tau)

    def set_additive_global_mean(self, value: float) -> None:
        self._additive_global_mean.fill_(float(value))

    def _maybe_add_cell_feature_noise(
        self, cell_features: torch.Tensor
    ) -> torch.Tensor:
        """Apply training-only Gaussian noise to cell features."""
        if (
            self.training
            and self.cell_feature_noise_std > 0.0
            and torch.is_floating_point(cell_features)
        ):
            noise = torch.randn_like(cell_features) * self.cell_feature_noise_std
            return cell_features + noise
        return cell_features

    def _effective_modality_dropout(self, base_probability: float) -> float:
        base = float(max(0.0, min(0.999, base_probability)))
        if base <= 0.0:
            return 0.0
        if self.modality_dropout_schedule == "constant":
            return base
        if self.modality_dropout_schedule == "warmup_decay":
            if self.total_epochs <= 1:
                return base
            progress = min(
                1.0, max(0.0, (float(self.current_epoch) - 1.0) / (self.total_epochs - 1.0))
            )
            final_scale = max(0.0, min(1.0, self.modality_dropout_final_scale))
            scale = 1.0 - ((1.0 - final_scale) * progress)
            return base * scale
        return base

    def _apply_modality_dropout(
        self,
        drug_emb: torch.Tensor,
        cell_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            return drug_emb, cell_emb

        p_drug = self._effective_modality_dropout(self.modality_dropout_drug)
        p_cell = self._effective_modality_dropout(self.modality_dropout_cell)
        if p_drug <= 0.0 and p_cell <= 0.0:
            return drug_emb, cell_emb

        batch_size = drug_emb.shape[0]
        keep_drug = torch.rand(batch_size, device=drug_emb.device) >= p_drug
        keep_cell = torch.rand(batch_size, device=cell_emb.device) >= p_cell

        both_dropped = (~keep_drug) & (~keep_cell)
        if both_dropped.any():
            fallback = torch.rand(int(both_dropped.sum().item()), device=drug_emb.device)
            keep_drug[both_dropped] = fallback >= 0.5
            keep_cell[both_dropped] = fallback < 0.5

        drug_keep_prob = max(1e-6, 1.0 - p_drug)
        cell_keep_prob = max(1e-6, 1.0 - p_cell)

        dropped_cell = ~keep_cell.bool()
        dropped_drug = ~keep_drug.bool()

        drug_scale = torch.ones(batch_size, device=drug_emb.device, dtype=drug_emb.dtype)
        cell_scale = torch.ones(batch_size, device=cell_emb.device, dtype=cell_emb.dtype)
        drug_scale[dropped_cell & keep_drug.bool()] = 1.0 / drug_keep_prob
        cell_scale[dropped_drug & keep_cell.bool()] = 1.0 / cell_keep_prob

        keep_drug = keep_drug.to(drug_emb.dtype).unsqueeze(-1)
        keep_cell = keep_cell.to(cell_emb.dtype).unsqueeze(-1)
        drug_scale = drug_scale.unsqueeze(-1)
        cell_scale = cell_scale.unsqueeze(-1)

        dropped_drug = drug_emb * keep_drug * drug_scale
        dropped_cell = cell_emb * keep_cell * cell_scale
        return dropped_drug, dropped_cell

    def _attach_view_components(
        self,
        components: dict[str, torch.Tensor],
        reference: torch.Tensor,
    ) -> None:
        """Attach the latest drug-view weights when the encoder provides them."""
        get_weights = getattr(self.drug_encoder, "get_last_view_weights", None)
        if get_weights is None:
            return
        weights = get_weights()
        if weights is None or weights.ndim != 3 or weights.shape[1] < 2:
            return
        weights = weights.to(device=reference.device, dtype=reference.dtype)
        if weights.shape[0] != reference.shape[0]:
            return
        components["selformer_view_weight"] = weights[:, 0, :]
        components["graph_view_weight"] = weights[:, 1, :]

    def _maybe_target_logits(
        self, structural_drug_emb: torch.Tensor
    ) -> torch.Tensor | None:
        """Predict the drug-target multi-hot from the structural embedding only."""
        if self.target_aux_head is None:
            return None
        return self.target_aux_head(structural_drug_emb)

    def _fuse_pathway(
        self,
        drug_emb: torch.Tensor,
        pathway_features: torch.Tensor | None,
    ) -> torch.Tensor:
        """Concatenate projected pathway features onto the drug embedding."""
        if self.pathway_projection is None:
            return drug_emb
        if pathway_features is None:
            raise ValueError(
                "use_pathway_input is enabled but pathway_features were not "
                "provided to forward()."
            )
        pathway_features = pathway_features.to(
            device=drug_emb.device, dtype=drug_emb.dtype
        )
        pathway_emb = self.pathway_projection(pathway_features)
        return torch.cat([drug_emb, pathway_emb], dim=-1)

    def forward(
        self,
        drug_emb: torch.Tensor,
        cell_features: torch.Tensor,
        return_components: bool = False,
        pathway_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict drug response from drug embeddings and cell features."""
        cell_features = self._maybe_add_cell_feature_noise(cell_features)
        cell_emb = self.cell_encoder(cell_features)
        if self.force_cell_blind:
            cell_emb = torch.zeros_like(cell_emb)

        target_logits = self._maybe_target_logits(drug_emb)

        drug_emb, cell_emb = self._apply_modality_dropout(drug_emb, cell_emb)
        fused_drug_emb = self._fuse_pathway(drug_emb, pathway_features)
        interaction = self.head(fused_drug_emb, cell_emb)
        if self.response_decomposition == "none":
            if return_components:
                components = {
                    "prediction": interaction,
                    "interaction": interaction,
                }
                if target_logits is not None:
                    components["target_logits"] = target_logits
                return components
            return interaction

        cell_effect = self.cell_effect_head(cell_emb)
        global_mean = self._additive_global_mean.to(dtype=interaction.dtype)
        drug_effect = self.drug_effect_head(drug_emb)
        prediction = global_mean + drug_effect + cell_effect + interaction
        if return_components:
            components = {
                "prediction": prediction,
                "drug_effect": drug_effect,
                "cell_effect": cell_effect,
                "interaction": interaction,
                "global_mean": global_mean,
            }
            if target_logits is not None:
                components["target_logits"] = target_logits
            self._attach_view_components(components, prediction)
            return components
        return prediction

    def predict_from_smiles(
        self,
        smiles: list[str],
        cell_features: torch.Tensor,
    ) -> torch.Tensor:
        """Predict drug response directly from SMILES strings."""
        drug_emb = self.drug_encoder.encode_smiles(smiles).to(cell_features.device)
        return self.forward(drug_emb, cell_features)

    def encode_drugs(self, smiles: list[str], batch_size: int = 32) -> torch.Tensor:
        """Encode drugs in batches for caching."""
        return self.drug_encoder.encode_batch(smiles, batch_size)
