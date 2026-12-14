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


def discover_fold_checkpoints(run_dir: Path | str) -> list[tuple[int, Path]]:
    """List (fold index, path) pairs of the native per-fold checkpoints of a run."""
    found = []
    for path in sorted(Path(run_dir).glob("fold*.pt")):
        match = _FOLD_PATTERN.search(path.name)
        if match:
            found.append((int(match.group(1)), path))
    if not found:
        raise FileNotFoundError(f"No fold*.pt checkpoints under {run_dir}")
    return sorted(found)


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
