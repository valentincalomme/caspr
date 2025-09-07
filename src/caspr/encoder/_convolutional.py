from torch import nn

from ._base import Encoder


class ConvolutionalEncoder(Encoder):
    """Encoder based on a convolutional neural network (CNN)."""

    __slots__ = ("__encoder", "__in_dim", "__out_dim")

    def __init__(
        self,
        in_dim: int = 32,
        out_dim: int = 32,
        *,
        window_size: int = 7,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)

        if in_dim < 1 or out_dim < 1:
            msg = "Invalid dimensions: must be strictly positive"
            raise ValueError(msg)

        if window_size < 1:
            msg = "Invalid window_size: must be strictly positive"
            raise ValueError(msg)

        if num_layers < 1:
            msg = "Invalid num_layers: must be strictly positive"
            raise ValueError(msg)
        if not (0 <= dropout < 1):
            msg = "Invalid dropout: must be between 0 and 1"
            raise ValueError(msg)

        self.__encoder = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            *[
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=out_dim,
                        out_channels=out_dim,
                        kernel_size=window_size,
                        padding=window_size // 2,
                    ),
                    nn.GELU(),
                    nn.Dropout(p=dropout),
                )
                for _ in range(num_layers)
            ],
            nn.LayerNorm(out_dim),
        )
