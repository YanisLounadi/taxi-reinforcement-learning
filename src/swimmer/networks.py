"""PyTorch networks for the Swimmer agents.

Unlike the Taxi DQN (which one-hot embeds a discrete state), Swimmer's
observation is a continuous 8-D vector fed straight into an MLP.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


def mlp(
    sizes: Sequence[int],
    activation: type[nn.Module] = nn.ReLU,
    output_activation: type[nn.Module] | None = None,
) -> nn.Sequential:
    """Build a multi-layer perceptron from a list of layer sizes."""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
        elif output_activation is not None:
            layers.append(output_activation())
    return nn.Sequential(*layers)


class MLPQNetwork(nn.Module):
    """Q-network for the discretised-action DQN: obs vector -> Q-value per action."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.net = mlp([obs_dim, *hidden_sizes, n_actions])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Actor(nn.Module):
    """Deterministic policy for TD3: obs vector -> continuous action in [-1, 1]."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.net = mlp([obs_dim, *hidden_sizes, action_dim], output_activation=nn.Tanh)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Critic(nn.Module):
    """Q-function for TD3: (obs, action) -> scalar value."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.net = mlp([obs_dim + action_dim, *hidden_sizes, 1])

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=1)).squeeze(1)
