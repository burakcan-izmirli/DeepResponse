"""Strategy resolution and instantiation for the DeepResponse pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

from config.constants import PROJECT_ROOT, RESPONSE_FEATURES_FILENAME
from dataset_creator.cross_domain import cross_domain_dataset_creator as cross_domain
from config.defaults import DefaultConfig
from src.comet.initialize import create_comet_experiment
from src.dataset.cell_stratified_dataset_strategy import CellStratifiedDatasetStrategy
from src.dataset.cross_domain_dataset_strategy import CrossDomainDatasetStrategy
from src.dataset.drug_cell_stratified_dataset_strategy import DrugCellStratifiedDatasetStrategy
from src.dataset.drug_stratified_dataset_strategy import DrugStratifiedDatasetStrategy
from src.dataset.base_dataset_strategy import (
    OMICS_ORDER,
    load_gene_axis,
    load_omics_features,
)
from src.dataset.random_split_dataset_strategy import RandomSplitDatasetStrategy
from src.models.pretrained_model import architecture_config_overrides, load_pretrained_model
from src.training import RandomSplitTrainingStrategy, StratifiedSplitTrainingStrategy

_DEFAULTS = DefaultConfig()


class StrategyResolver:
    """Resolve and instantiate strategies from CLI arguments."""

    def __init__(self, args) -> None:
        self.args = args
        self._pretrained_model = None
        self.dataset_strategy = None

    def __getattr__(self, name: str):
        """Fall back to *args* then *DefaultConfig* for any attribute."""
        if name == "args":
            raise AttributeError(name)
        args = object.__getattribute__(self, "args")
        try:
            return getattr(args, name)
        except AttributeError:
            pass
        try:
            return getattr(_DEFAULTS, name)
        except AttributeError:
            raise AttributeError(
                f"'{type(self).__name__}' has no attribute '{name}' "
                f"(not in args or DefaultConfig)"
            ) from None

    def get_pretrained_model(self):
        """Load the pretrained model once, when fine-tuning was requested."""
        pretrained_model = getattr(self.args, "pretrained_model", None)
        if pretrained_model and self._pretrained_model is None:
            self._pretrained_model = load_pretrained_model(pretrained_model)
            logging.info(
                "Fine-tuning from %s (%d genes, omics mask %s)",
                pretrained_model,
                len(self._pretrained_model.gene_axis),
                self._pretrained_model.omics_mask,
            )
            self._apply_architecture_overrides(self._pretrained_model)
        return self._pretrained_model

    def _apply_architecture_overrides(self, pretrained) -> None:
        """Replace architecture settings with the pretrained model's, the only valid source."""
        overridden = []
        for name, value in architecture_config_overrides(pretrained.architecture).items():
            current = getattr(self, name, None)
            if current != value:
                overridden.append(f"{name}={current!r}->{value!r}")
            setattr(self.args, name, value)
        if overridden:
            logging.info(
                "Architecture taken from the pretrained model, overriding: %s",
                ", ".join(overridden),
            )
        if int(self.trainable_encoder_layers) == 0 and str(self.finetune_scope) == "full":
            logging.warning(
                "Scope 'full' trains every unfrozen parameter, but this model was pretrained "
                "with trainable_encoder_layers=0, so its SELFormer layers stay frozen."
            )

    def _validate_gene_axis(self, pretrained) -> None:
        """Reject processed cell features whose gene order differs from the pretrained model's."""
        axis = load_gene_axis(self.get_dataset_path())
        if axis != pretrained.gene_axis:
            shared = len(set(axis) & set(pretrained.gene_axis))
            raise ValueError(
                f"The cell features in {self.get_data_dir()} are on a different gene axis than "
                f"the pretrained model: {len(axis)} genes against {len(pretrained.gene_axis)}, "
                f"{shared} shared. Rebuild them on the model's gene order, or give the omics "
                f"as per-channel CSVs ({', '.join(name + '.csv' for name in OMICS_ORDER)})."
            )

    def get_data_dir(self) -> Path:
        """Return the directory holding this run's response and cell feature files."""
        data_dir = getattr(self.args, "data_dir", None)
        if data_dir:
            return Path(data_dir)
        if self.split_type == "cross_domain":
            return self._cross_domain_dir(self.data_source)
        return PROJECT_ROOT / "dataset_creator" / self.data_source / "processed"

    def _cross_domain_dir(self, source: str) -> Path:
        """Where one side of a cross-domain pair keeps its shared-axis dataset."""
        if self.evaluation_source is None:
            raise ValueError("evaluation_source must be provided for cross_domain split type.")
        try:
            directory = cross_domain.pair_directory(self.data_source, self.evaluation_source) / source
        except ValueError:
            return PROJECT_ROOT / "dataset_creator" / source / "processed"
        if not (directory / RESPONSE_FEATURES_FILENAME).is_file():
            raise FileNotFoundError(
                f"{directory} holds no cross-domain dataset. Both sides are built on the shared "
                "gene axis by\n  python -m dataset_creator.cross_domain.cross_domain_dataset_creator"
                f" --sources {self.data_source} {self.evaluation_source}\n"
                "after the two standalone datasets have been created. The standalone datasets are "
                "on their own wider gene axes and must not be used for a cross-domain run."
            )
        return directory

    def get_cell_feature_overrides(self) -> dict:
        """Build the dataset keyword arguments that replace the processed npz and its statistics."""
        pretrained = self.get_pretrained_model()
        if pretrained is None:
            supplied = [
                name for name in OMICS_ORDER
                if (self.get_data_dir() / f"{name}.csv").exists()
            ]
            if supplied:
                raise ValueError(
                    f"The omics tables in {self.get_data_dir()} ({', '.join(supplied)}) need a "
                    "gene axis; give --pretrained_model so the gene order of the trained model "
                    "can be used."
                )
            return {}

        override = load_omics_features(
            str(self.get_data_dir()), pretrained.gene_axis, self._mask_values()
        )
        if override is None:
            self._validate_gene_axis(pretrained)
        else:
            self._warn_about_dropped_channels(pretrained)
        overrides = {
            "cell_feature_stats": (
                pretrained.cell_feature_mean,
                pretrained.cell_feature_std,
            )
        }
        if override is not None:
            overrides["cell_features_override"] = override
        return overrides

    def _mask_values(self) -> list[float]:
        """Return this run's omics mask as four numbers."""
        return [float(value) for value in str(self.omics_mask).split(",")]

    def _warn_about_dropped_channels(self, pretrained) -> None:
        """Warn when the run reads fewer omics channels than the pretrained model was trained on."""
        dropped = [
            OMICS_ORDER[i]
            for i, (before, now) in enumerate(zip(pretrained.omics_mask, self._mask_values()))
            if before != 0.0 and now == 0.0
        ]
        if dropped:
            logging.warning(
                "The pretrained model read the omics mask %s, so switching off %s changes the "
                "input distribution its cell encoder was trained on.",
                pretrained.omics_mask,
                ", ".join(dropped),
            )

    def get_comet_strategy(self):
        """Return a Comet ML experiment or None."""
        return create_comet_experiment(self.use_comet)

    def get_dataset_path(self) -> str:
        """Return the primary dataset CSV path for the configured data source."""
        return str(self.get_data_dir() / RESPONSE_FEATURES_FILENAME)

    def get_evaluation_dataset_path(self) -> str:
        """Return the evaluation dataset CSV path for cross-domain runs."""
        if self.evaluation_source is None:
            raise ValueError("evaluation_source must be provided for cross_domain split type.")
        return str(self._cross_domain_dir(self.evaluation_source) / RESPONSE_FEATURES_FILENAME)

    def _validate_config(self) -> None:
        """Warn about misconfigured options that would have no effect."""
        if (
            str(getattr(self, "modality_dropout_schedule", "")) == "warmup_decay"
            and float(getattr(self, "modality_dropout_drug", 0.0)) == 0.0
            and float(getattr(self, "modality_dropout_cell", 0.0)) == 0.0
        ):
            logging.warning(
                "modality_dropout_schedule is 'warmup_decay' but both "
                "modality_dropout_drug and modality_dropout_cell are 0.0 — "
                "the schedule has no effect."
            )
        if (
            str(getattr(self, "response_decomposition", "none")) == "dual_view_additive"
            and str(getattr(self, "bounded_output", "none")) != "none"
        ):
            raise ValueError(
                "response_decomposition=dual_view_additive requires bounded_output=none."
            )

    def get_split_strategy(self) -> dict:
        """Instantiate and return the dataset and training strategy pair."""
        self.get_pretrained_model()
        self._validate_config()
        split_type = self.split_type
        dataset_path = self.get_dataset_path()

        dataset_kwargs = dict(
            n_splits=self.n_splits,
            hard_validation=self.hard_validation,
            ood_weighting=self.ood_weighting,
            residual_target=self.residual_target,
            omics_mask=getattr(self, "omics_mask", "1,1,1,1"),
            split_order=str(getattr(self, "split_order", "shuffle")),
            training_mode=str(getattr(self, "training_mode", "standard")),
            use_pathway_target_features=bool(
                getattr(self, "use_pathway_input", False)
            )
            or bool(getattr(self, "use_target_aux_loss", False)),
            **self.get_cell_feature_overrides(),
        )

        if split_type == "random":
            return self._resolved(
                RandomSplitDatasetStrategy(dataset_path, **dataset_kwargs),
                RandomSplitTrainingStrategy(),
            )
        if split_type == "cell_stratified":
            return self._resolved(
                CellStratifiedDatasetStrategy(dataset_path, **dataset_kwargs),
                StratifiedSplitTrainingStrategy(),
            )
        if split_type == "drug_stratified":
            return self._resolved(
                DrugStratifiedDatasetStrategy(dataset_path, **dataset_kwargs),
                StratifiedSplitTrainingStrategy(),
            )
        if split_type == "drug_cell_stratified":
            return self._resolved(
                DrugCellStratifiedDatasetStrategy(dataset_path, **dataset_kwargs),
                StratifiedSplitTrainingStrategy(),
            )
        if split_type == "cross_domain":
            return self._resolved(
                CrossDomainDatasetStrategy(
                    dataset_path,
                    self.get_evaluation_dataset_path(),
                    **dataset_kwargs,
                ),
                RandomSplitTrainingStrategy(),
            )
        raise ValueError(f"Unknown split_type: {split_type!r}")

    def _resolved(self, dataset_strategy, training_strategy) -> dict:
        """Keep the instantiated dataset strategy reachable and return the strategy pair."""
        self.dataset_strategy = dataset_strategy
        return {"dataset": dataset_strategy, "training": training_strategy}
