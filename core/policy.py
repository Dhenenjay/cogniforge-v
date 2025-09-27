"""Lightweight policy networks."""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


class SimplePolicy(nn.Module):
    """Two-layer MLP policy with 64 hidden units per layer."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        if obs_dim <= 0 or act_dim <= 0:
            raise ValueError("obs_dim and act_dim must be positive integers")

        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """Compute raw action scores for a batch of observations."""

        if obs.dtype != torch.float32:
            obs = obs.float()
        return self.net(obs)

    def act(self, obs: Iterable[float]) -> torch.Tensor:
        """Convenience method for single-observation inference."""

        if isinstance(obs, torch.Tensor):
            tensor_obs = obs.unsqueeze(0) if obs.dim() == 1 else obs
        else:
            tensor_obs = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self.forward(tensor_obs)
        return logits.squeeze(0)
