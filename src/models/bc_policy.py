"""State-to-action MLP policy for the Panda Lift BC baseline."""

import torch
from torch import nn


class BehaviourCloningPolicy(nn.Module):
    """Predict a normalized robot action from a normalized state vector."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int = 7,
        hidden_dims: tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(previous_dim, hidden_dim), nn.ReLU()])
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, action_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)
