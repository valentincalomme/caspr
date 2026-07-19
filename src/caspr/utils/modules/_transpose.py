from typing import TYPE_CHECKING, override

from torch import nn

if TYPE_CHECKING:
    from torch import Tensor


class Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.__dim0 = dim0
        self.__dim1 = dim1

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x.transpose(self.__dim0, self.__dim1)
