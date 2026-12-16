"""Validate the fitted decision critic associated with a saved evaluation."""
from __future__ import annotations

import json

from .model_identity import validate_reused_critic


FIT_RECEIPT_FIELDS = ("backbone", "task", "training_seed", "checkpoint_id",
                      "critic_repeat", "fit_seed", "fit_settings")


def verify_fitted_artifact(path, row, context):
    """Bind a fresh evaluation to the fit receipt and actual critic bytes."""
    try:
        expected = {k: row[k] for k in FIT_RECEIPT_FIELDS}
        receipt = json.loads(path.with_name("critic_fit.json").read_text(encoding="utf-8"))
        payload = path.with_name("decision_critic.msgpack").read_bytes()
        if not payload or validate_reused_critic(expected, receipt, payload) != row.get("decision_critic_id"):
            raise ValueError("evaluation and saved critic identity differ")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{context} cannot verify fitted critic artifacts for {path}: {exc}") from exc
    return row


def claim_output_directory(path):
    """One writer per known experiment directory, with no reuse on retry."""
    path.mkdir(parents=True, exist_ok=False)
    return path
