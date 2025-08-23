from typing import Self, override

import torch
from torch import nn


class EmbeddingTable(nn.Module):
    """Simple embedding table."""

    __slots__ = ("__dim", "__max_size", "__oov", "__optimizer", "__table")

    def __init__(self, dim: int = 32, max_size: int | None = None) -> None:
        super().__init__()

        if dim < 1:
            msg = "Invalid dim: must be strictly positive."
            raise ValueError(msg)

        if max_size is not None and max_size < 1:
            msg = "Invalid dim: must be strictly positive."
            raise ValueError(msg)

        self.__dim = dim
        self.__max_size = max_size
        self.__oov = self.initialize_embedding()
        self.__table = nn.ParameterDict()

        self.__optimizer: torch.optim.Optimizer | None = None

    def bind_optimizer(self, optimizer: torch.optim.Optimizer) -> Self:
        """Binds an optimizer to the embedder."""
        self.__optimizer = optimizer
        self.__optimizer.add_param_group({"params": list(self.__table.values())})
        return self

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
        # nn.ParamDict doesn't allow empty strings as keys or strings containing '.'
        item = str(hash(item))

        if item not in self.__table:
            if self.__max_size is not None and len(self.__table) >= self.__max_size:
                return self.__oov
            self.__table[item] = self.initialize_embedding()
            if self.__optimizer is not None:
                self.__optimizer.add_param_group({"params": [self.__table[item]]})

        embedding: torch.Tensor = self.__table[item]
        return embedding

    def initialize_embedding(
        self, mean: float = 0.0, std: float = 0.02
    ) -> nn.Parameter:
        """Create a new learnable vector with Normal(mean, std)."""
        return nn.Parameter(torch.normal(mean=mean, std=std, size=(self.__dim,)))
