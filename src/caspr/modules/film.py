"""Simple, batched FiLM (Feature-wise Linear Modulation).

FiLM applies per-feature scale/shift from a conditioning signal:
    y = gamma(cond) * x + beta(cond)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

import torch
from torch import nn

if TYPE_CHECKING:
    from torch import Tensor


class FiLM(nn.Module):
    """Feature-wise Linear Modulation."""

    __slots__ = ("__feature_dim", "__in_dim", "__layer", "__use_tanh_gamma")

    def __init__(
        self,
        in_dim: int = 32,
        feature_dim: int = 32,
        *,
        use_tanh_gamma: bool = True,
        initial_gamma: float = 1.0,
        initial_beta: float = 0.0,
    ) -> None:
        super().__init__()  # required by pytorch

        self.__in_dim = in_dim
        self.__feature_dim = feature_dim
        self.__use_tanh_gamma = use_tanh_gamma

        self.__layer = nn.Linear(feature_dim, 2 * in_dim, bias=True)

        # Initialize the layer such that it is near identity at first.
        with torch.no_grad():
            nn.init.zeros_(self.__layer.weight)
            bias = torch.empty(2 * in_dim)
            bias[:in_dim] = (
                torch.atanh(torch.tensor(initial_gamma).clamp(-0.999, 0.999))
                if use_tanh_gamma
                else initial_gamma
            )
            bias[in_dim:] = initial_beta
            self.__layer.bias.copy_(bias)

    @override
    def forward(self, vectors: Tensor, features: Tensor) -> Tensor:
        """Apply the feature onto the feature using FiLM."""
        if vectors.shape[:-1] != features.shape[:-1]:
            msg = "Leading shapes of the vectors and features must match."
            raise ValueError(msg)
        if vectors.shape[-1] != self.__in_dim:
            msg = f"The vectors' dimension must be `{self.in_dim=}`."
            raise ValueError(msg)
        if features.shape[-1] != self.__feature_dim:
            msg = f"The features' dimension must be `{self.feature_dim=}`."
            raise ValueError(msg)

        gamma, beta = self.__layer(features).split(self.__in_dim, dim=-1)

        if self.__use_tanh_gamma:
            gamma = torch.tanh(gamma)  # bounded scale in (-1,1)

        return cast("torch.Tensor", gamma * vectors + beta)

    @property
    def in_dim(self) -> int:
        """The input dimension of the token onto which a feature is applied."""
        return self.__in_dim

    @property
    def out_dim(self) -> int:
        """The dimension of the token after the feature is applied."""
        return self.__in_dim

    @property
    def feature_dim(self) -> int:
        """The dimension of the feature being applied."""
        return self.__in_dim
