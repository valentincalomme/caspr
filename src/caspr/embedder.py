from collections.abc import Iterable
from typing import override

import torch
from torch import nn

from caspr.token import Token


class EmbeddingTable(nn.Module):
    """Simple embedding table."""

    __slots__ = ("__dim", "__max_size", "__oov", "__table")

    def __init__(self, dim: int, max_size: int | None = None) -> None:
        super().__init__()
        self.__dim = dim
        self.__max_size = max_size
        self.__table = nn.ParameterDict()
        self.__oov = self.initialize_embedding()

    def initialize_embedding(
        self, mean: float = 0.0, std: float = 0.02
    ) -> nn.Parameter:
        """Create a new learnable vector with Normal(mean, std)."""
        return nn.Parameter(torch.normal(mean=mean, std=std, size=(self.__dim,)))

    @override
    def forward(self, item: str) -> torch.Tensor:
        """Return the embedding for that item."""
        if item not in self.__table:
            if self.__max_size is not None and len(self.__table) >= self.__max_size:
                return self.__oov
            self.__table[item] = self.initialize_embedding()
        embedding: torch.Tensor = self.__table[item]
        return embedding

    @property
    def num_embeddings(self) -> int:
        """The number of embeddings in the table."""
        return len(self.__table)

    @property
    def dim(self) -> int:
        """The dimension of the embedding's table."""
        return self.__dim

    @property
    def max_size(self) -> int | None:
        """The table's maximum size. Does not include the default/OOV item."""
        return self.__max_size


class Embedder(nn.Module):
    """Simple embedder."""

    __slots__ = (
        "__decoder",
        "__in_dim",
        "__out_dim",
        "__projection_kv",
        "__projection_out",
        "__projection_q",
        "__table_feature",
        "__table_key",
        "__tables",
    )

    def __init__(self, out_dim: int = 32, in_dim: int = 32) -> None:
        super().__init__()
        if out_dim <= 0 or in_dim <= 0:
            msg = "Invalid dimensions: must be strictly positive."
            raise ValueError(msg)

        self.__in_dim = in_dim
        self.__out_dim = out_dim

        self.__table_key = EmbeddingTable(dim=self.__in_dim)
        self.__table_feature = EmbeddingTable(dim=self.__in_dim)
        self.__tables = nn.ModuleDict()

        self.__projection_q = nn.Linear(self.__in_dim * 2, self.__in_dim)
        self.__projection_kv = nn.Linear(self.__in_dim + self.__out_dim, self.__in_dim)

        self.__decoder = nn.TransformerDecoderLayer(
            d_model=self.__in_dim,
            nhead=1,
            dim_feedforward=self.__in_dim * 2,
            dropout=0.0,
            activation="gelu",
            norm_first=True,
            batch_first=True,
        )

        self.__projection_out = nn.Linear(self.__in_dim, self.__out_dim)

    def embed(self, token: Token) -> torch.Tensor:
        """Embed a token."""
        if token.key not in self.__tables:
            self.__tables[token.key] = EmbeddingTable(dim=self.__in_dim)

        query = self.__projection_q(
            torch.cat(
                (self.__table_key(token.key), self.__tables[token.key](token.value)),
                dim=0,
            )
        )

        target = query.unsqueeze(0).unsqueeze(0)
        memory = torch.stack(
            [query]
            + [
                self.__projection_kv(
                    torch.cat((
                        self.__table_feature(feature.name),
                        self.embed(feature.token) * feature.weight,
                    ))
                )
                for feature in token.features
            ]
        ).unsqueeze(0)

        embedding: torch.Tensor = self.__projection_out(
            self.__decoder(tgt=target, memory=memory)[:, 0, :].squeeze(0)
        )
        return embedding

    @override
    def forward(self, tokens: Iterable[Token]) -> torch.Tensor:
        """Return a tensor with each token embedded."""
        return torch.stack([self.embed(token) for token in tokens])

    @property
    def in_dim(self) -> int:
        """The internal dimension of the raw embeddings."""
        return self.__in_dim

    @property
    def out_dim(self) -> int:
        """The dimension of the module's output."""
        return self.__out_dim
