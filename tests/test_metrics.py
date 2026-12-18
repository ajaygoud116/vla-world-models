import numpy as np

from src.evaluation.metrics import action_metrics


def test_zero_error_metrics():
    target = np.zeros((3, 7), dtype=np.float32)
    result = action_metrics(target, target)
    assert result["mae"] == 0.0
    assert result["rmse"] == 0.0
