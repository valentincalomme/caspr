from typing import TYPE_CHECKING, cast, override

import torch
from bidict import bidict
from torch import nn

from ._mixins import DynamicModule
from ._table import EmbeddingTable

if TYPE_CHECKING:
    from bidict import MutableBidirectionalMapping


class EmbeddingBank(DynamicModule):
    __slots__ = ("__dim", "__mapping", "__optimizer", "__tables")

    def __init__(self, dim: int) -> None:
        super().__init__()

        if dim < 1:
            msg = "Invalid dimension: must be strictly positive."
            raise ValueError(msg)

        self.__dim = dim
        self.__tables = nn.ModuleDict()
        self.__mapping: MutableBidirectionalMapping[str, str] = bidict()

    @property
    def out_dim(self) -> int:
        """The dimension of each embedding table in the bank."""
        return self.__dim

    @override
    def forward(self, key: str, value: str) -> torch.Tensor:
        index = self.__mapping.setdefault(key, str(len(self.__mapping)))

        if index not in self.__tables:
            self.__tables[index] = table = EmbeddingTable(dim=self.out_dim)
            if self.optimizer is not None:
                table.bind_optimizer(self.optimizer)

        return cast("torch.Tensor", self.__tables[index](value))
