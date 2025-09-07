from collections.abc import Mapping
from typing import TYPE_CHECKING, Self, cast, override

import torch
from bidict import bidict
from torch import nn

from caspr.utils.mixins import DynamicModuleMixin

from ._table import EmbeddingTable

if TYPE_CHECKING:
    from bidict import MutableBidirectionalMapping


class EmbeddingBank(DynamicModuleMixin):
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

    @property
    def tables(self) -> Mapping[str, EmbeddingTable]:
        """Provide an accessible view of the tables in the bank."""
        return {
            self.__mapping.inverse[key]: cast("EmbeddingTable", table)
            for key, table in self.__tables.items()
        }

    def contains(self, key: str) -> bool:
        """Whether the bank contains the particular table key."""
        return key in self.tables

    def add(self, key: str, table: EmbeddingTable | None = None) -> Self:
        """Add a new table to the bank if it doesn't already exist."""
        if key in self.__mapping:
            if table is not None:
                msg = "Invalid table override: cannot override an existing table."
                raise ValueError(msg)
            return self

        if table is not None and table.out_dim != self.out_dim:
            msg = "Dimension mismatch: table must have the same dimension as the bank."
            raise ValueError(msg)

        table = table or EmbeddingTable(dim=self.out_dim)

        self.__mapping[key] = index = str(len(self.__mapping))
        self.__tables[index] = table

        if self.optimizer is not None:
            table.bind_optimizer(self.optimizer)

        return self

    @override
    def forward(self, *, key: str, value: str) -> torch.Tensor:
        return cast("torch.Tensor", self.add(key).tables[key](value))
