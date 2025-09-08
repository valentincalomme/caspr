from typing import override

from torch import nn


class Selector(nn.Module):
    """Simple module selecting a particular output from modules returning tuples."""

    __slots__ = ("__index",)

    def __init__(self, index: int = 0) -> None:
        super().__init__()
        self.__index = index

    @override
    def forward(self, x: tuple[object, ...]) -> object:
        """Select the desired index from the tuple of outputs."""
        return x[self.__index]
