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
        self.__mapping: MutableBidirectionalMapping[str, int] = bidict()
        self.__max_size = max_size
        self.__oov = nn.Parameter(torch.normal(mean=0.0, std=0.2, size=(self.__dim,)))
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

    @override
    def forward(self, item: str) -> torch.Tensor:
        """Return the embedding for that item."""
        # If the item is known, and we return its embedding
        if item in self.__mapping:
            return cast("torch.Tensor", self.__table[str(self.__mapping[item])])

        # If it's unknown and the table can't grow, we return the default oov embedding
        if self.max_size is not None and self.num_embeddings >= self.max_size:
            return self.__oov

        # Otherwise, we grow the table by adding the string to the mapping
        self.__mapping[item] = new_index = len(self.__mapping)
        # And setting the initial value for the item to the default oov one
        self.__table[str(new_index)] = self.__oov.detach().clone()

        # if an optimizer is bound to the table, we let it know about the new parameter
        if self.__optimizer is not None:
            self.__optimizer.add_param_group({"params": [self.__table[str(new_index)]]})

        # and we return the newly created embedding
        return cast("torch.Tensor", self.__table[str(new_index)])

    def bind_optimizer(self, optimizer: torch.optim.Optimizer) -> Self:
        """Binds an optimizer and adds all untracked parameters."""
        self.__optimizer = optimizer

        self.__optimizer.add_param_group(
            {
                "params": list(
                    set(self.parameters()).difference(
                        {
                            parameter
                            for group in optimizer.param_groups
                            for parameter in group["params"]
                        }
                    )
                )
            }
        )

        return self
