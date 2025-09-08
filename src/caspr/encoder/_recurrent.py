from __future__ import annotations

from typing import ClassVar, Literal, TypedDict, Unpack, override

from torch import nn

from caspr.utils.modules import Selector

from ._base import Encoder


class RecurrentEncoder(Encoder):
    """Encoder based on a recurrent neural network (RNN)."""

    __slots__ = ("__encoder", "__in_dim", "__out_dim")

    defaults: ClassVar[Args] = {"bidirectional": True, "dropout": 0.0, "bias": True}

    def __init__(
        self,
        /,
        cell_type: Literal["gru", "lstm"] = "lstm",
        *,
        in_dim: int = 32,
        out_dim: int = 32,
        num_layers: int = 1,
        **kwargs: Unpack[Args],
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim, num_layers=num_layers)

        kwargs = {**self.defaults, **kwargs}

        self.__encoder = nn.Sequential(
            (nn.LSTM if cell_type == "lstm" else nn.GRU)(
                input_size=self.in_dim,
                hidden_size=self.out_dim,
                num_layers=self.num_layers,
                batch_first=True,
                **kwargs,
            ),
            Selector(0),
            nn.Linear(
                self.out_dim * (1 + (kwargs.get("bidirectional") is True)), self.out_dim
            ),
            nn.LayerNorm(self.out_dim),
        )

    @property
    @override
    def encoder(self) -> nn.Module:
        """The internal module used by that encoder."""
        return self.__encoder


class Args(TypedDict, total=False):
    bias: bool
    dropout: float
    bidirectional: bool
    device: object | None
    dtype: object | None
