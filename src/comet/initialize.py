"""Comet ML integration."""

from __future__ import annotations

import logging
import os
from typing import Any


def create_comet_experiment(use_comet: bool) -> Any | None:
    """Create a Comet experiment if enabled, otherwise return None."""
    if not use_comet:
        logging.info("Comet integration was skipped.")
        return None

    try:
        from comet_ml import Experiment
        from dotenv import load_dotenv

        load_dotenv("./dev.env")
        experiment = Experiment(
            api_key=os.environ.get("api_key"),
            project_name=os.environ.get("project_name"),
            workspace=os.environ.get("workspace"),
            auto_histogram_tensorboard_logging=True,
            auto_histogram_weight_logging=True,
            auto_histogram_gradient_logging=True,
            auto_histogram_activation_logging=True,
        )
        run_tag = os.environ.get("COMET_RUN_TAG")
        if run_tag:
            experiment.set_name(run_tag)
            for piece in run_tag.split("__"):
                experiment.add_tag(piece)
        logging.info("Comet was integrated successfully.")
        return experiment
    except Exception as exc:
        logging.warning("Comet init failed (%s); proceeding without experiment logging.", exc)
        return None
