import torch

from src.models.bc_policy import BehaviourCloningPolicy


def test_policy_output_shape():
    model = BehaviourCloningPolicy(input_dim=33, action_dim=7)
    output = model(torch.zeros(4, 33))
    assert output.shape == (4, 7)
