"""Load trained DeepResponse runs and their fold checkpoints for inference."""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from config.constants import PROJECT_ROOT
from src.models import create_model, model_kwargs_from_config

logger = logging.getLogger(__name__)

_FOLD_PATTERN = re.compile(r"fold(\d+)\.pt$")
_SWA_PATTERN = re.compile(r"fold(\d+)_swa\.pt$")
SHRINKAGE_FILENAME = "drug_mean_shrinkage.json"
CHECKPOINT_CHANNELS = ("native", "swa", "validation_selected")


def file_sha256(path: Path | str) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_run_config(run_dir: Path | str, logs_dir: Path | str | None = None) -> Path:
    """Locate the one results JSON whose process id matches a run directory."""
    run_id = Path(run_dir).name
    pid = run_id.rsplit("_pid", 1)[-1] if "_pid" in run_id else ""
    if not pid.isdigit():
        raise FileNotFoundError(
            f"Run directory {run_id} does not end in a _pid<number> suffix, so its training "
            "arguments cannot be identified; pass the results JSON with --run-config."
        )

    roots = [Path(logs_dir)] if logs_dir is not None else sorted(PROJECT_ROOT.glob("logs*"))
    matches: list[Path] = []
    for root in roots:
        matches.extend(
            Path(path)
            for path in glob.glob(str(root / "**" / f"*_pid{pid}_results.json"), recursive=True)
        )
    matches = sorted(set(matches))

    if not matches:
        raise FileNotFoundError(
            f"No results JSON named *_pid{pid}_results.json found for run {run_id}; "
            "pass the file explicitly with --run-config."
        )
    if len(matches) > 1:
        listed = "\n  ".join(str(path) for path in matches)
        raise FileNotFoundError(
            f"Process id {pid} of run {run_id} matches {len(matches)} results files, so the "
            f"training arguments are ambiguous; pass one with --run-config:\n  {listed}"
        )
    return matches[0]


def load_run_config(config_path: Path | str) -> SimpleNamespace:
    """Read the training arguments of a run from its results JSON."""
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    args = payload.get("args", payload)
    if not isinstance(args, dict) or "drug_representation_mode" not in args:
        raise ValueError(f"{config_path} does not contain a training argument record.")
    return SimpleNamespace(**args)


def fold_shrinkage_record(run_dir: Path | str, fold_idx: int) -> dict | None:
    """Read what a run stored about one fold's shrinkage, or None when it stored nothing."""
    path = Path(run_dir) / "results" / str(fold_idx) / SHRINKAGE_FILENAME
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def fold_checkpoints(run_dir: Path | str) -> dict[str, dict[int, Path]]:
    """Every per-fold checkpoint of a run, as a mapping of channel to fold index and path."""
    run_dir = Path(run_dir)
    found: dict[str, dict[int, Path]] = {"native": {}, "swa": {}}
    for path in sorted(run_dir.glob("fold*.pt")):
        if match := _FOLD_PATTERN.search(path.name):
            found["native"][int(match.group(1))] = path
        elif match := _SWA_PATTERN.search(path.name):
            found["swa"][int(match.group(1))] = path
    if not found["native"]:
        raise FileNotFoundError(f"No fold*.pt checkpoints under {run_dir}")
    return found


def channel_of_checkpoint(path: Path | str) -> str:
    """Which channel a checkpoint file belongs to, by the name the training run gave it."""
    name = Path(path).name
    if _SWA_PATTERN.search(name):
        return "swa"
    if _FOLD_PATTERN.search(name):
        return "native"
    raise ValueError(f"{name} is not a fold<n>.pt or fold<n>_swa.pt checkpoint.")


def resolve_checkpoint_channel(run_dir: Path | str) -> str:
    """Which channel a run is predicted with when the caller asked for none."""
    folds = sorted(fold_checkpoints(run_dir)["native"])
    records = [fold_shrinkage_record(run_dir, fold_idx) is not None for fold_idx in folds]
    if all(records):
        return "validation_selected"
    if any(records):
        covered = [fold for fold, has in zip(folds, records) if has]
        raise FileNotFoundError(
            f"Only folds {covered} of {run_dir} carry {SHRINKAGE_FILENAME}, so the run has no "
            "single prediction method. Name one with --checkpoint-channel."
        )
    return "native"


def discover_fold_checkpoints(
    run_dir: Path | str,
    channel: str = "native",
) -> list[tuple[int, Path]]:
    """List (fold index, path) pairs of a run's per-fold checkpoints on one channel."""
    if channel not in CHECKPOINT_CHANNELS:
        raise ValueError(f"Unknown checkpoint channel {channel!r}, expected one of {CHECKPOINT_CHANNELS}.")
    run_dir = Path(run_dir)
    found = fold_checkpoints(run_dir)
    native, swa = found["native"], found["swa"]

    if channel == "native":
        return sorted(native.items())
    if channel == "swa":
        if not swa:
            raise FileNotFoundError(
                f"No fold*_swa.pt checkpoints under {run_dir}. SWA averaging starts half way "
                "through the epoch budget, so a run that stopped earlier has none."
            )
        if missing := sorted(set(native) - set(swa)):
            raise FileNotFoundError(
                f"Folds {missing} of {run_dir} have no fold<n>_swa.pt, so an SWA ensemble would "
                f"cover {len(swa)} of {len(native)} folds. Predict with --checkpoint-channel "
                "native or validation_selected instead."
            )
        return sorted(swa.items())

    selected = []
    for fold_idx, path in sorted(native.items()):
        record = fold_shrinkage_record(run_dir, fold_idx)
        if record is None:
            raise FileNotFoundError(
                f"Fold {fold_idx} of {run_dir} has no {SHRINKAGE_FILENAME}, so it made no "
                "validation choice between its checkpoints. Only a run trained with "
                "--drug_mean_shrinkage records one."
            )
        chosen = str(record.get("checkpoint", ""))
        if chosen not in ("native", "swa"):
            raise ValueError(
                f"The shrinkage record of fold {fold_idx} of {run_dir} names "
                f"{chosen!r} as its checkpoint, which is neither 'native' nor 'swa', so the "
                "weights it was measured with are unknown."
            )
        if chosen == "native":
            selected.append((fold_idx, path))
            continue
        if fold_idx not in swa:
            raise FileNotFoundError(
                f"Fold {fold_idx} selected its SWA checkpoint on validation, but "
                f"{run_dir / f'fold{fold_idx}_swa.pt'} is missing."
            )
        selected.append((fold_idx, swa[fold_idx]))
    return selected


def build_model(
    config: SimpleNamespace,
    cell_input_shape: tuple,
    device: str,
) -> nn.Module:
    """Create the model described by a run configuration, matching the training factory call."""
    return create_model(
        **model_kwargs_from_config(config, cell_input_shape),
        device=device,
    )


def load_checkpoint_weights(model: nn.Module, checkpoint_path: Path | str) -> dict:
    """Load one checkpoint into the model with strict key matching and return its metadata."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    metadata = (
        {key: value for key, value in payload.items() if isinstance(value, (int, float, str))}
        if isinstance(payload, dict)
        else {}
    )
    logger.info("Loaded %s (epoch %s)", checkpoint_path, metadata.get("epoch", "?"))
    return metadata
