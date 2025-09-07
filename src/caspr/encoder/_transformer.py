from __future__ import annotations

from typing import ClassVar, Literal, TypedDict, Unpack

from torch import nn

from ._base import Encoder


class TransformerEncoder(Encoder):
    """Encoder based on a transformer network."""

    __slots__ = ("__encoder", "__in_dim", "__out_dim")

    defaults: ClassVar[Args] = {
        "nhead": 1,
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
                    d_model=self.out_dim, batch_first=True, **kwargs
                ),
                num_layers=self.num_layers,
            ),
        )


class Args(TypedDict, total=False):
    nhead: int
    dim_feedforward: int
    dropout: float
    activation: Literal["relu", "gelu"]
    layer_norm_eps: float
    norm_first: bool
    bias: bool
    device: object | None
    dtype: object | None
