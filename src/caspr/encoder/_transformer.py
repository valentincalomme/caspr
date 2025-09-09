from __future__ import annotations

from typing import ClassVar, Literal, TypedDict, Unpack, override

from torch import nn

from ._base import Encoder


class TransformerEncoder(Encoder):
    """Encoder based on a transformer network."""

    __slots__ = ("__encoder", "__in_dim", "__out_dim")

    defaults: ClassVar[Args] = {
        "bias": True,
        "dropout": 0.0,
        "activation": "gelu",
    }

    def __init__(
        self,
        *,
        in_dim: int = 32,
        out_dim: int = 32,
        num_layers: int = 1,
        nhead: int = 1,
        **kwargs: Unpack[Args],
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim, num_layers=num_layers)

        self.defaults.setdefault("dim_feedforward", self.in_dim * 4)

        kwargs = {**self.defaults, **kwargs}

        self.__encoder = nn.Sequential(
            # Project input to the desired output dimension
            nn.Linear(self.in_dim, self.out_dim),
            # Stack of encoder layers
            nn.TransformerEncoder(
                encoder_layer=nn.TransformerEncoderLayer(
                    d_model=self.out_dim, nhead=nhead, batch_first=True, **kwargs
                ),
                num_layers=self.num_layers,
                # this suppresses a warning
                enable_nested_tensor=nhead % 2 == 0,
            ),
        )

    @property
    @override
    def encoder(self) -> nn.Module:
        """The internal module used by that encoder."""
        return self.__encoder


class Args(TypedDict, total=False):
    dim_feedforward: int
    """The dimension of the feedforward layer in the transformer block."""

    dropout: float
    """Dropout to apply in the transformer block."""

    activation: Literal["relu", "gelu"]
    """Non-linear activiation in the feedforward block."""

    layer_norm_eps: float
    """Epsilon for the normalization layer."""

    norm_first: bool
    """Whether to apply normalization before or after the attention block."""

    bias: bool
    """Whether to add a bias to the linear layers of the feedforward block."""

    device: object | None
    dtype: object | None
