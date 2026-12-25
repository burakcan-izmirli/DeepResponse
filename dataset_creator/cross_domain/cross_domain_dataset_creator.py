"""Project two verified standalone datasets onto their shared gene axis."""
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from dataset_creator.common.common_dataset_creator import BaseDatasetCreator

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CREATOR_ROOT = PROJECT_ROOT / "dataset_creator"
RESPONSE_FILENAME = "drug_response_features.csv"
FEATURES_FILENAME = "cell_line_features.npz"
AXIS_FILENAME = "gene_axis.csv"
GENE_AXIS_KEY = "__gene_axis__"
PAIRS = {("gdsc", "ccle"): "gdsc_ccle"}


class _AxisReader(BaseDatasetCreator):
    """Only the shared gene-axis helpers of the base creator are needed here."""

    def create_dataset(self) -> pd.DataFrame:
        raise NotImplementedError("This reader resolves gene axes, it creates no dataset.")


def pair_name(first: str, second: str) -> str:
    """The directory name of a prepared cross-domain pair, in either order."""
    key = tuple(sorted((str(first), str(second))))
    for sources, name in PAIRS.items():
        if tuple(sorted(sources)) == key:
            return name
    known = ", ".join(sorted("/".join(sorted(s)) for s in PAIRS))
    raise ValueError(f"No cross-domain pair is defined for {first} and {second}. Known pairs: {known}.")


def pair_directory(first: str, second: str) -> Path:
    """Where a prepared pair's projected datasets live."""
    return CREATOR_ROOT / "cross_domain" / pair_name(first, second)


def shared_axis(sources: Tuple[str, str]) -> List[str]:
    """The common gene order of a pair, read from the standalone axes themselves."""
    ordered = tuple(sorted(str(source) for source in sources))
    reader = _AxisReader(CREATOR_ROOT / ordered[0])
    axes = {source: reader.load_gene_axis(CREATOR_ROOT / source / "processed" / AXIS_FILENAME)
            for source in ordered}
    for source, axis in axes.items():
        if not axis:
            raise ValueError(f"The standalone {source} dataset has an empty gene axis.")
    common = set(axes[ordered[0]]).intersection(axes[ordered[1]])
    if not common:
        raise ValueError(f"The standalone axes of {ordered[0]} and {ordered[1]} do not overlap.")
    axis = [gene for gene in axes[ordered[0]] if gene in common]
    other = [gene for gene in axes[ordered[1]] if gene in common]
    if axis != other:
        raise ValueError(
            f"The standalone axes of {ordered[0]} and {ordered[1]} order their shared genes "
            "differently, so there is no one shared order to project onto."
        )
    return axis


def load_standalone(source: str) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], List[str]]:
    """One standalone dataset: its responses, its per-cell omics and its gene axis."""
    processed = CREATOR_ROOT / source / "processed"
    response_path = processed / RESPONSE_FILENAME
    features_path = processed / FEATURES_FILENAME
    for path in (response_path, features_path, processed / AXIS_FILENAME):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing. Build the standalone dataset first with "
                f"python -m dataset_creator.{source}.{source}_dataset_creator"
            )
    responses = pd.read_csv(response_path)
    payload = np.load(features_path, allow_pickle=True)
    if GENE_AXIS_KEY not in payload.files:
        raise ValueError(f"{features_path} carries no {GENE_AXIS_KEY}.")
    stored_axis = [str(gene) for gene in payload[GENE_AXIS_KEY].tolist()]
    reader = _AxisReader(CREATOR_ROOT / source)
    axis_file = reader.load_gene_axis(processed / AXIS_FILENAME)
    if stored_axis != axis_file:
        raise ValueError(
            f"{features_path} and {processed / AXIS_FILENAME} disagree: "
            f"{len(stored_axis)} genes against {len(axis_file)}."
        )
    features = {key: payload[key] for key in payload.files if key != GENE_AXIS_KEY}
    return responses, features, stored_axis


def project(features: Dict[str, np.ndarray], axis: List[str], target: List[str]) -> Dict[str, np.ndarray]:
    """Keep the target genes of every cell, in the target order."""
    position = {gene: index for index, gene in enumerate(axis)}
    missing = [gene for gene in target if gene not in position]
    if missing:
        raise ValueError(f"{len(missing)} target genes are absent from the source axis, e.g. {missing[:5]}.")
    columns = np.asarray([position[gene] for gene in target], dtype=int)
    projected = {}
    for cell, matrix in features.items():
        array = np.asarray(matrix)
        if array.ndim != 2 or array.shape[1] != len(axis):
            raise ValueError(f"Cell {cell} has shape {array.shape}, expected (channels, {len(axis)}).")
        projected[cell] = array[:, columns].astype(np.float32, copy=False)
    return projected


def write_projected(destination: Path, responses: pd.DataFrame, features: Dict[str, np.ndarray],
                    axis: List[str]) -> None:
    """Write one side of a pair, leaving the standalone outputs untouched."""
    destination.mkdir(parents=True, exist_ok=True)
    responses.to_csv(destination / RESPONSE_FILENAME, index=False)
    np.savez_compressed(
        destination / FEATURES_FILENAME,
        **features,
        **{GENE_AXIS_KEY: np.asarray(axis, dtype=str)},
    )
    pd.DataFrame({"gene_name": axis}).to_csv(destination / AXIS_FILENAME, index=False)


def build(first: str = "gdsc", second: str = "ccle") -> Path:
    """Build both sides of one cross-domain pair from the standalone datasets."""
    sources = (str(first), str(second))
    directory = pair_directory(*sources)
    target = shared_axis(sources)
    logger.info("Shared gene axis of %s and %s: %d genes.", sources[0], sources[1], len(target))
    for source in sources:
        responses, features, axis = load_standalone(source)
        projected = project(features, axis, target)
        write_projected(directory / source, responses, projected, target)
        logger.info(
            "%s: %d cells x %d channels x %d genes, %d response rows -> %s",
            source,
            len(projected),
            next(iter(projected.values())).shape[0] if projected else 0,
            len(target),
            len(responses),
            directory / source,
        )
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description="Project two standalone datasets onto their shared gene axis.")
    parser.add_argument("--sources", nargs=2, default=["gdsc", "ccle"], metavar=("FIRST", "SECOND"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    directory = build(*args.sources)
    print(f"Cross-domain datasets written under {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
