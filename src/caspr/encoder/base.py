from torch import nn


class Encoder(nn.Module):
    """Task-agnostic encoder."""

    __slots__ = ("__in_dim", "__out_dim")

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()

        self.__in_dim = in_dim
        self.__out_dim = out_dim

    @property
    def in_dim(self) -> int:
        """The encoder's input dimension."""
        return self.__in_dim

    @property
    def out_dim(self) -> int:
        """The encoder's output dimension."""
        return self.__out_dim
