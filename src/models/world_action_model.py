"""Action-conditioned latent dynamics and an action-independent baseline."""
from __future__ import annotations
import torch
from torch import nn

class WorldActionModel(nn.Module):
    """Predict z[t+1] from (z[t], a[t]) using residual prediction."""
    def __init__(self, latent_dim: int = 512, action_dim: int = 7, hidden_dim: int = 512):
        super().__init__()
        self.latent_dim, self.action_dim = latent_dim, action_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim))
    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        if latent.shape[:-1] != action.shape[:-1]:
            raise ValueError("Latent and action batch dimensions must match")
        return latent + self.net(torch.cat((latent, action), dim=-1))

class ActionIndependentModel(nn.Module):
    """Control baseline: predicts next latent without seeing the action."""
    def __init__(self, latent_dim: int = 512, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim))
    def forward(self, latent: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        return latent + self.net(latent)
