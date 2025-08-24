from typing import TYPE_CHECKING, Self, cast, override

import torch
from bidict import bidict
from torch import nn

if TYPE_CHECKING:
    from bidict import MutableBidirectionalMapping


class EmbeddingTable(nn.Module):
    """An embedding table matches strings to  embeddings."""

    __slots__ = ("__dim", "__mapping", "__max_size", "__oov", "__optimizer", "__table")

    def __init__(self, dim: int = 32, max_size: int | None = None) -> None:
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
        self.__oov = nn.Parameter(torch.zeros(self.__dim))
        self.__table = nn.ParameterDict()

        self.__optimizer: torch.optim.Optimizer | None = None

    @property
    def num_embeddings(self) -> int:
        """The number of embeddings in the table."""
        return len(self.__table)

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
        return self.max_size is not None and self.num_embeddings >= self.max_size

    @property
    def default_embedding(self) -> torch.Tensor:
        return self.__oov

    @override
    def forward(self, item: str) -> torch.Tensor:
        """Return the embedding for that item, add the item to the table if needed."""
        return self.add(item).get_embedding(item)

    def contains(self, item: str) -> bool:
        """Whether the table contains a particular item."""
        return item in self.__mapping

    def get_embedding(self, item: str) -> torch.Tensor:
        """Return the embedding linked to this item, or the default embedding."""
        if not self.contains(item):
            return self.default_embedding

        return cast("torch.Tensor", self.__table[self.__mapping[item]])

    def add(self, item: str) -> Self:
        """Add if the item isn't in the table and the table can grow."""
        if self.contains(item) or self.is_full:
            return self

        # Add the new item to the index mapping
        self.__mapping[item] = index = str(self.num_embeddings)

        # And set the initial value for the item to the default oov one
        self.__table[index] = self.__oov.detach().clone()

        # If present, attach the new embedding to the optimizer
        if self.__optimizer is not None:
            self.__optimizer.add_param_group({"params": [self.__table[index]]})

        return self

    def bind_optimizer(self, optimizer: torch.optim.Optimizer) -> Self:
        """Binds an optimizer and adds all untracked parameters."""
        self.__optimizer = optimizer

        self.__optimizer.add_param_group({
            "params": list(
                set(self.parameters()).difference({
                    parameter
                    for group in optimizer.param_groups
                    for parameter in group["params"]
                })
            )
        })

        return self
