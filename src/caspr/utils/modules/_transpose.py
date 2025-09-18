from typing import override

from torch import Tensor, nn


class Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.__dim0 = dim0
        self.__dim1 = dim1

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x.transpose(self.__dim0, self.__dim1)
