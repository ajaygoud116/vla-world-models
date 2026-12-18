"""Metrics for offline action prediction; not a substitute for task success."""

import numpy as np


def action_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    if predictions.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch: predictions {predictions.shape}, targets {targets.shape}"
        )
    errors = predictions - targets
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "per_action_mae": np.mean(np.abs(errors), axis=0).tolist(),
        "per_action_rmse": np.sqrt(np.mean(errors**2, axis=0)).tolist(),
    }
