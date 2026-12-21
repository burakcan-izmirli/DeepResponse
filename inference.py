"""CLI entry point for predicting drug response with trained DeepResponse checkpoints."""

from __future__ import annotations

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import torch

from config.constants import SELFIES_DRUG_MODES
from src.inference.checkpoints import (
    CHECKPOINT_CHANNELS,
    discover_fold_checkpoints,
    file_sha256,
    find_run_config,
    fold_checkpoints,
    fold_shrinkage_record,
    load_run_config,
    resolve_checkpoint_channel,
)
from src.inference.config import load_inference_config
from src.models.pretrained_model import load_pretrained_model
from src.inference.predictor import (
    DEFAULT_BATCH_SIZE,
    assemble_prediction_table,
    available_cell_ids,
    compound_library_from_records,
    incomplete_compound_report,
    load_compound_library,
    pretrained_cell_features,
    predict_with_pretrained_model,
    resolve_inference_omics_mask,
    predict_with_run,
    resolve_cell_ids,
    validate_run_supported,
)


def _shrinkage_choice(value: str) -> bool:
    """Read the true or false that may follow --shrinkage."""
    if str(value).lower() in {"true", "false"}:
        return str(value).lower() == "true"
    raise argparse.ArgumentTypeError(f"--shrinkage takes true or false, got: {value}")


def parse_arguments() -> argparse.Namespace:
    """Parse the inference arguments."""
    parser = argparse.ArgumentParser(
        description="Predict drug response for a compound library across selected cell lines."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="JSON file listing the compounds to predict and, optionally, the cell lines.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Pretrained model directory; the alternative to --run-dir for a published model.",
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        default=None,
        help="Checkpoint directory of a training run; repeat to ensemble several runs.",
    )
    parser.add_argument(
        "--run-config",
        action="append",
        default=None,
        help="Results JSON holding a run's training arguments (defaults to the matching logs entry).",
    )
    checkpoint_choice = parser.add_mutually_exclusive_group()
    checkpoint_choice.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="Use only these fold checkpoints instead of every fold*.pt of the run directory.",
    )
    parser.add_argument("--library", default=None, help="CSV file with one compound per row.")
    parser.add_argument("--smiles-column", default="smiles", help="SMILES column of the library.")
    parser.add_argument("--id-column", default=None, help="Compound identifier column.")
    parser.add_argument("--name-column", default=None, help="Compound name column.")
    parser.add_argument(
        "--cell-lines",
        default=None,
        help="Comma-separated cell-line names or DepMap ACH ids, or 'all' for every cell line "
             "with omics features.",
    )
    parser.add_argument(
        "--omics-dir",
        default=None,
        help="With --model, finite CSV values override matching NPZ entries. "
             "Directory of per-channel omics CSVs (gene_expression.csv, crispr.csv, "
             "copy_number_variation.csv, methylation.csv), one row per cell line and one column "
             "per gene.",
    )
    parser.add_argument(
        "--omics-mask",
        default=None,
        help="Comma-separated binary mask over the 4 omics channels, to read fewer of them than "
             "the model was trained on; defaults to the model's own mask.",
    )
    parser.add_argument(
        "--extra-cell-features",
        action="append",
        default=None,
        help="Additional npz files with omics features for cell lines outside the dataset.",
    )
    parser.add_argument(
        "--output-dir", required=True, help="Directory for predictions and provenance."
    )
    parser.add_argument("--device", default=None, help="Torch device for inference.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Compounds encoded and predicted per chunk; bounds how much stays on the device.",
    )
    parser.add_argument(
        "--shrinkage",
        nargs="?",
        const=True,
        default=None,
        type=_shrinkage_choice,
        help="Pull each prediction towards the training mean of its compound, by the alpha the "
             "run or model chose on its own validation rows. Compounds absent from training keep "
             "their raw prediction. Left out, it follows whether the checkpoint in use carries "
             "an alpha, so a run or model trained without the option is predicted raw.",
    )
    checkpoint_choice.add_argument(
        "--checkpoint-channel",
        default=None,
        choices=CHECKPOINT_CHANNELS,
        help="Which per-fold checkpoint of a run to predict with: the best-validation one, its "
             "SWA average, or whichever of the two that fold's validation comparison chose. "
             "Left out, a run that recorded a validation choice is predicted with it. Name the "
             "files themselves with --checkpoint instead",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Predict only the first N compounds; outputs are written under a separate name.",
    )
    return parser.parse_args()


def resolve_cell_selection(selection: str | list[str] | None) -> list[str] | str:
    """Turn the requested cell lines into a list of names or the all-cell-lines marker."""
    if selection is None:
        raise SystemExit("Give the cell lines with --cell-lines, or 'cell_lines' in --config.")
    if isinstance(selection, list):
        return selection
    value = selection.strip()
    if value.lower() == "all":
        return "all"
    return [name for name in value.split(",") if name.strip()]


def resolve_runs(args: argparse.Namespace) -> list[tuple]:
    """Resolve each requested run into its directory, configuration and fold checkpoints."""
    run_dirs = args.run_dir
    run_configs = args.run_config or [None] * len(run_dirs)
    if len(run_configs) != len(run_dirs):
        raise SystemExit("--run-config must be given once per --run-dir, or not at all.")

    runs = []
    for run_dir, config_path in zip(run_dirs, run_configs):
        run_dir = Path(run_dir)
        config_path = Path(config_path) if config_path else find_run_config(run_dir)
        config = load_run_config(config_path)
        if args.checkpoint:
            channel = None
            available = [
                (fold, path)
                for paths in fold_checkpoints(run_dir).values()
                for fold, path in sorted(paths.items())
            ]
        else:
            channel = args.checkpoint_channel or resolve_checkpoint_channel(run_dir)
            available = discover_fold_checkpoints(run_dir, channel)
        runs.append((run_dir, config_path, config, available, channel))

    requested_checkpoints = args.checkpoint
    selected_by_run: dict[Path, list[tuple[int, Path]]] = {}
    if requested_checkpoints:
        requested = {Path(path).resolve(): path for path in requested_checkpoints}
        for run_dir, _config_path, _config, checkpoints, _channel in runs:
            matched = [(fold, path) for fold, path in checkpoints if path.resolve() in requested]
            selected_by_run[run_dir] = matched
            for _fold, path in matched:
                requested.pop(path.resolve(), None)
        if requested:
            listed = ", ".join(sorted(requested.values()))
            raise SystemExit(
                f"These checkpoints are not fold checkpoints of the given run directories: {listed}"
            )
        runs = [
            (run_dir, config_path, config, selected_by_run[run_dir], channel)
            for run_dir, config_path, config, _checkpoints, channel in runs
            if selected_by_run.get(run_dir)
        ]
    for _run_dir, _config_path, config, _checkpoints, _channel in runs:
        validate_run_supported(config)
    return runs


def main() -> None:
    """Run inference and write the predictions plus a provenance record."""
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = dt.datetime.now().isoformat(timespec="seconds")

    if bool(args.model) == bool(args.run_dir):
        raise SystemExit("Give either --model (a pretrained model) or --run-dir, not both.")
    if args.model and (args.run_config or args.checkpoint):
        raise SystemExit("--run-config and --checkpoint require --run-dir.")
    if args.model and args.checkpoint_channel is not None:
        raise SystemExit(
            "--checkpoint-channel chooses between a run's fold checkpoints and needs --run-dir. "
            "A pretrained model holds the one checkpoint its training run exported."
        )
    if args.run_dir and (args.omics_mask is not None or args.omics_dir is not None):
        raise SystemExit("--omics-mask and --omics-dir require --model.")
    if not args.library and (args.id_column or args.name_column or args.smiles_column != "smiles"):
        raise SystemExit("Column arguments require --library.")
    if args.limit < 0 or args.batch_size < 1:
        raise SystemExit("--limit must be non-negative and --batch-size must be positive.")

    compounds: list[dict] | None = None
    configured_cells: list[str] | str | None = None
    if args.config:
        compounds, configured_cells = load_inference_config(args.config)
    if args.library:
        compounds = None
    elif compounds is None:
        raise SystemExit("Give a compound library with --library, or 'compounds' in --config.")
    cell_names = resolve_cell_selection(args.cell_lines or configured_cells)

    requested_device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = requested_device if torch.cuda.is_available() or requested_device == "cpu" else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrained = load_pretrained_model(args.model) if args.model else None
    runs = [] if pretrained is not None else resolve_runs(args)
    require_selfies = (
        str(pretrained.architecture.get("drug_representation_mode")) in SELFIES_DRUG_MODES
        if pretrained is not None
        else any(
            str(config.drug_representation_mode) in SELFIES_DRUG_MODES
            for _, _, config, _, _ in runs
        )
    )

    if compounds is not None:
        library, rejected = compound_library_from_records(compounds, require_selfies=require_selfies)
    else:
        library, rejected = load_compound_library(
            args.library,
            smiles_column=str(args.smiles_column),
            id_column=args.id_column,
            name_column=args.name_column,
            require_selfies=require_selfies,
        )
    limit = int(args.limit)
    if limit:
        library = library.head(limit).reset_index(drop=True)

    extra_features = args.extra_cell_features
    omics_mask = None
    if pretrained is not None:
        omics_mask = resolve_inference_omics_mask(pretrained, args.omics_mask)
        raw_features = pretrained_cell_features(
            pretrained, args.omics_dir, extra_features, omics_mask=omics_mask
        )
        selected = list(raw_features) if cell_names == "all" else cell_names
        cells = resolve_cell_ids(selected, known_ids=set(raw_features))
        logging.info("Predicting %d compounds on %d cell lines", len(library), len(cells))
        shrinkage = (
            bool(pretrained.drug_mean_shrinkage) if args.shrinkage is None else args.shrinkage
        )
        fold_predictions, records = predict_with_pretrained_model(
            pretrained,
            library,
            cells,
            raw_features,
            device,
            batch_size=int(args.batch_size),
            omics_mask=omics_mask,
            shrinkage=shrinkage,
        )
        run_provenance = [
            {
                "model": str(Path(args.model).resolve()),
                "gene_axis_length": len(pretrained.gene_axis),
                "omics_mask": omics_mask,
                "trained_omics_mask": pretrained.omics_mask,
                "target_transform": pretrained.target_transform,
                "drug_representation_mode": str(
                    pretrained.architecture.get("drug_representation_mode")
                ),
                "provenance": pretrained.provenance,
                "shrinkage": shrinkage,
            }
        ]
    else:
        known_ids = None
        if cell_names == "all" or any(
            config.data_source == "custom" for _, _, config, _, _ in runs
        ):
            sources = {str(config.data_source) for _, _, config, _, _ in runs}
            if cell_names == "all" and len(sources) > 1:
                logging.warning(
                    "The runs use the data sources %s; 'all' takes the cell lines of %s.",
                    sorted(sources), runs[0][2].data_source,
                )
            available = available_cell_ids(runs[0][2], extra_features)
            known_ids = set(available)
            if cell_names == "all":
                cell_names = available
        cells = resolve_cell_ids(cell_names, known_ids=known_ids)
        logging.info("Predicting %d compounds on %d cell lines", len(library), len(cells))

        fold_predictions = []
        records = []
        run_provenance = []
        for run_dir, config_path, config, checkpoints, channel in runs:
            stored = [fold_shrinkage_record(run_dir, fold) is not None for fold, _ in checkpoints]
            shrinkage = all(stored) if args.shrinkage is None else args.shrinkage
            if shrinkage and not all(stored):
                raise SystemExit(
                    f"{sum(stored)} of the {len(stored)} folds of {run_dir} carry a shrinkage "
                    "record, so shrinkage cannot be applied to every fold. Only a run trained "
                    "with --drug_mean_shrinkage records one. Predict with --shrinkage false, or "
                    "name the folds that have one with --checkpoint."
                )
            predictions, run_records = predict_with_run(
                config,
                run_dir,
                library,
                cells,
                device,
                checkpoints=checkpoints,
                cache_dir=output_dir / "fold_statistics",
                batch_size=int(args.batch_size),
                extra_feature_paths=extra_features,
                shrinkage=shrinkage,
                checkpoint_channel=channel,
            )
            fold_predictions.extend(predictions)
            records.extend(run_records)
            run_provenance.append(
                {
                    "run": run_dir.name,
                    "run_config": str(config_path),
                    "split_type": str(config.split_type),
                    "partition_seed": int(config.random_state),
                    "data_source": str(config.data_source),
                    "drug_representation_mode": str(config.drug_representation_mode),
                    "response_decomposition": str(
                        getattr(config, "response_decomposition", "none")
                    ),
                    "use_pathway_input": bool(getattr(config, "use_pathway_input", False)),
                    "shrinkage": shrinkage,
                }
            )

    if not fold_predictions:
        raise SystemExit("No checkpoint produced predictions.")

    table = assemble_prediction_table(library, cells, fold_predictions)
    tag = f"limit{limit}" if limit else "full"
    predictions_path = output_dir / f"predictions_{tag}.csv"
    table.to_csv(predictions_path, index=False)

    rejected_path = None
    if not rejected.empty:
        rejected_path = output_dir / f"rejected_compounds_{tag}.csv"
        rejected.to_csv(rejected_path, index=False)
        logging.warning(
            "%d compounds were excluded before inference; see %s", len(rejected), rejected_path
        )

    incomplete = incomplete_compound_report(table)
    missing = int(table["checkpoints_used"].eq(0).sum())
    incomplete_path = None
    if not incomplete.empty:
        incomplete_path = output_dir / f"incomplete_compounds_{tag}.csv"
        incomplete.to_csv(incomplete_path, index=False)
        logging.warning(
            "%d of %d compounds were not predicted by every checkpoint (%d have no prediction at "
            "all); see %s",
            len(incomplete),
            len(table),
            missing,
            incomplete_path,
        )

    provenance = {
        "started": started,
        "finished": dt.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "config": str(Path(args.config).resolve()) if args.config else None,
        "device": str(device),
        "calibration": "none, raw model outputs",
        "library": str(Path(args.library).resolve()) if args.library else None,
        "library_sha256": file_sha256(args.library) if args.library else None,
        "compound_source": "configuration file" if compounds is not None else "library CSV",
        "omics_dir": str(Path(args.omics_dir).resolve()) if args.omics_dir else None,
        "compounds": int(len(table)),
        "rejected_compounds": int(len(rejected)),
        "rejected_csv": str(rejected_path) if rejected_path else None,
        "cell_lines": [{"display_name": display, "depmap_id": ach} for display, ach in cells],
        "runs": run_provenance,
        "checkpoints": records,
        "n_checkpoints": len(fold_predictions),
        "batch_size": int(args.batch_size),
        "incomplete_compounds": int(len(incomplete)),
        "compounds_without_prediction": missing,
        "incomplete_csv": str(incomplete_path) if incomplete_path else None,
        "output_csv": str(predictions_path),
        "output_sha256": file_sha256(predictions_path),
    }
    provenance_path = output_dir / f"provenance_{tag}.json"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    logging.info("Saved %s", predictions_path)
    logging.info("Saved %s", provenance_path)


if __name__ == "__main__":
    main()
