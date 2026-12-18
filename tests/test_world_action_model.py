import torch
from src.models.world_action_model import WorldActionModel, ActionIndependentModel

def test_world_model_shape_and_finite():
    y=WorldActionModel(32,7,64)(torch.randn(4,32),torch.randn(4,7))
    assert y.shape==(4,32) and torch.isfinite(y).all()
def test_action_independent_shape():
    assert ActionIndependentModel(32,64)(torch.randn(3,32),torch.randn(3,7)).shape==(3,32)
def test_world_model_rejects_batch_mismatch():
    try: WorldActionModel(32,7,64)(torch.randn(2,32),torch.randn(3,7))
    except ValueError: return
    raise AssertionError('Expected shape validation')
