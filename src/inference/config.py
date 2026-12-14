"""Read the JSON file that lists the compounds and cell lines to predict."""

from __future__ import annotations

import json
from pathlib import Path

CONFIG_KEYS = {"compounds", "cell_lines"}


def load_inference_config(path: Path | str) -> tuple[list[dict], list[str] | str | None]:
    """Read the compound list and the cell-line selection of an inference configuration."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"{path} is a {type(raw).__name__}, expected an object.")
    unknown = sorted(set(raw) - CONFIG_KEYS)
    if unknown:
        raise KeyError(f"{path} has unsupported keys {unknown}; allowed: {sorted(CONFIG_KEYS)}.")

    compounds = raw.get("compounds")
    if compounds is None:
        raise KeyError(f"{path} has no 'compounds' entry.")
    if not isinstance(compounds, list):
        raise TypeError(f"'compounds' is a {type(compounds).__name__}, expected a list of objects.")

    cell_lines = raw.get("cell_lines")
    if cell_lines is None:
        return compounds, None
    if isinstance(cell_lines, str):
        if cell_lines.strip().lower() != "all":
            raise ValueError("'cell_lines' as a string may only be \"all\"; otherwise give a list.")
        return compounds, "all"
    if not isinstance(cell_lines, list):
        raise TypeError(
            f"'cell_lines' is a {type(cell_lines).__name__}, expected \"all\" or a list of names."
        )
    return compounds, [str(name) for name in cell_lines]
