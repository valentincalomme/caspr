from collections.abc import Mapping
from typing import TYPE_CHECKING, Self, override

import torch
from bidict import bidict
from torch import nn

from caspr.utils.mixins import DynamicModuleMixin

if TYPE_CHECKING:
    from bidict import MutableBidirectionalMapping


class EmbeddingTable(DynamicModuleMixin):
    """Dynamic embedding table matching strings to embeddings."""

    __slots__ = (
        "__dim",
        "__mapping",
        "__max_size",
        "__optimizer",
        "__reserved",
        "__table",
    )

    def __init__(self, dim: int = 32, *, max_size: int | None = None) -> None:
        super().__init__()

        if dim < 1:
            msg = "Invalid dim: must be strictly positive."
            raise ValueError(msg)

        if max_size is not None and max_size < 1:
            msg = "Invalid dim: must be strictly positive."
            raise ValueError(msg)

        self.__dim = dim
        self.__mapping: MutableBidirectionalMapping[str, str] = bidict()
        self.__max_size = max_size

        self.__reserved = nn.ParameterDict({
            key: nn.Parameter(torch.normal(mean=0.0, std=1 / 3.0, size=(dim,)))
            for key in ("oov", "mask", "placeholder")
        })

        self.__table = nn.ParameterDict()

    @property
    def embeddings(self) -> Mapping[str, torch.Tensor]:
        """Provide an accessible view of the embeddings in the table."""
        return {
            self.__mapping.inverse[key]: embedding
            for key, embedding in self.__table.items()
        }

    @property
    def out_dim(self) -> int:
        """The dimension of the embedding's table."""
        return self.__dim

    @property
    def max_size(self) -> int | None:
        """The table's maximum size. Does not include the default/OOV item."""
        return self.__max_size

    @property
    def is_full(self) -> bool:
        """Whether the table has reached its maximum size."""
        return self.max_size is not None and len(self.embeddings) >= self.max_size

    @property
    def reserved(self) -> Mapping[str, torch.Tensor]:
        """The reserved embeddings for this table."""
        return dict(self.__reserved)

    @override
    def forward(self, item: str) -> torch.Tensor:
        """Return the embedding for that item, add the item to the table if needed."""
        if self.add(item).contains(item):
            return self.embeddings[item]
        return self.reserved["oov"]

    def contains(self, item: str) -> bool:
        """Whether the table contains a particular item."""
        return item in self.embeddings

    def add(self, item: str) -> Self:
        """Add if the item isn't in the table and the table can grow."""
        if self.contains(item) or self.is_full:
            return self

        # Add the new item to the index mapping
        self.__mapping[item] = index = str(len(self.embeddings))

        # And set the initial value for the item to the default oov one + an epsilon
        # to break up symmetry
        self.__table[index] = (
            self.reserved["oov"]
            .detach()
            .clone()
            .add(1e-3 * torch.rand_like(self.reserved["oov"]))
        )

        # If present, attach the new embedding to the optimizer
        if self.optimizer is not None:
            self.bind_optimizer(self.optimizer)

        return self
