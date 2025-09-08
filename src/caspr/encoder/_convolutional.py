from __future__ import annotations

from typing import ClassVar, TypedDict, Unpack, override

from torch import nn

from caspr.utils.modules import Transpose

from ._base import Encoder


class ConvolutionalEncoder(Encoder):
    """Encoder based on a convolutional neural network (CNN)."""

    __slots__ = ("__encoder", "__in_dim", "__out_dim")

    defaults: ClassVar[Args] = {"bias": True, "groups": 1}

    def __init__(
        self,
        *,
        in_dim: int = 32,
        out_dim: int = 32,
        window_size: int = 7,
        num_layers: int = 1,
        dropout: float = 0.0,
        **kwargs: Unpack[Args],
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim, num_layers=num_layers)

        kwargs = {**self.defaults, **kwargs}

        self.__encoder = nn.Sequential(
            nn.Linear(self.in_dim, self.out_dim),
            # Project the embeddings to the correct output dimension before convolutions
            *[
                nn.Sequential(
                    Transpose(1, 2),
                    nn.Conv1d(
                        in_channels=self.out_dim,
                        out_channels=self.out_dim,
                        kernel_size=window_size,
                        # these two arguments ensure the output sequence has the same
                        # length as the input sequence
                        padding=window_size // 2,
                        stride=1,
                        dilation=1,
                        # Other modes would add unnecessary information
                        padding_mode="zeros",
                        # the remaining optional arguments
                        **kwargs,
                    ),
                    Transpose(1, 2),
                    nn.GELU(),
                    nn.Dropout(p=dropout),
                    nn.LayerNorm(self.out_dim),
                )
            ]
            * self.num_layers,
        )

    @property
    @override
    def encoder(self) -> nn.Module:
        """The internal module used by that encoder."""
        return self.__encoder


class Args(TypedDict, total=False):
    groups: int
    bias: bool
    device: object | None
    dtype: object | None
