"""Simple, batched FiLM (Feature-wise Linear Modulation).

FiLM applies per-feature scale/shift from a conditioning signal:
    y = gamma(cond) * x + beta(cond)

Supports:
- Per-sample conditioning:   x: (B, D), cond: (B, C)
- Per-token conditioning:    x: (B, T, D), cond: (B, T, C)

Notes:
- Produces gamma,beta via a linear on 'cond' → 2*D, then splits.
- Optional tanh on gamma for stability.
- Works with arbitrary extra leading dims as long as the last dims match.

Usage:
    film = FiLM(d_in=D, d_cond=C)
    y = film(x, cond)  # shapes as above
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

import torch
from torch import nn

if TYPE_CHECKING:
    from torch import Tensor


class FiLM(nn.Module):
    """Feature-wise Linear Modulation."""

    def __init__(
        self,
        in_dim: int,
        d_cond: int,
        *,
        use_tanh_gamma: bool = True,
        init_gamma: float = 1.0,
        init_beta: float = 0.0,
    ) -> None:
        """d_in:  feature dimension of x.

        d_cond: dimension of conditioning vector
        use_tanh_gamma: if True, gamma = tanh(raw_gamma) for bounded scaling
        init_{gamma,beta}: initialize offsets of the last linear layer
        """
        super().__init__()
        self.d_in = int(in_dim)
        self.d_cond = int(d_cond)
        self.use_tanh_gamma = bool(use_tanh_gamma)

        self.to_params = nn.Linear(d_cond, 2 * in_dim, bias=True)
        # Initialize so the layer starts near identity: gamma≈init_gamma, beta≈init_beta
        with torch.no_grad():
            nn.init.zeros_(self.to_params.weight)
            bias = torch.empty(2 * in_dim)
            bias[:in_dim] = (
                torch.atanh(torch.tensor(init_gamma).clamp(-0.999, 0.999))
                if use_tanh_gamma
                else init_gamma
            )
            bias[in_dim:] = init_beta
            self.to_params.bias.copy_(bias)

    @override
    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """x:    (..., D).

        cond: (..., C)  broadcast shape must match x leading dims
        returns: (..., D)
        """
        if x.shape[:-1] != cond.shape[:-1]:
            msg = "Leading shapes of x and cond must match."
            raise ValueError(msg)
        if x.shape[-1] != self.d_in:
            msg = "Last dim of x must be d_in."
            raise ValueError(msg)
        if cond.shape[-1] != self.d_cond:
            msg = "Last dim of cond must be d_cond."
            raise ValueError(msg)
        gamma, beta = self.to_params(cond).split(self.d_in, dim=-1)

        if self.use_tanh_gamma:
            gamma = torch.tanh(gamma)  # bounded scale in (-1,1)

        return cast("torch.Tensor", gamma * x + beta)
