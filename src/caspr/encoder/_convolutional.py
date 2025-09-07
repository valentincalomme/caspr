from collections import OrderedDict

from torch import nn

from .base import Encoder


class ConvolutionalEncoder(Encoder):
    """Encoder based on a convolutional neural network (CNN)."""

    __slots__ = ("__encoder", "__in_dim", "__out_dim")

    def __init__(
        self, in_dim: int = 32, out_dim: int = 32, *, num_layers: int = 1
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        self.__encoder = nn.Sequential(
            OrderedDict([
                (
                    f"conv_{n}",
                    nn.Conv1d(in_channels=in_dim, out_channels=out_dim, kernel_size=1),
                )
                for n in range(num_layers)
            ])
        )
