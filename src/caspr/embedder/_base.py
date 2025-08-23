from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal, Self, TypedDict, Unpack, override

import torch
from bidict import bidict
from torch import nn

from caspr.embedder._table import EmbeddingTable
from caspr.token import Token

if TYPE_CHECKING:
    from bidict import MutableBidirectionalMapping


class Embedder(nn.Module):
    """Embedder combining a token's key, value and features with a transformer layer."""

    __slots__ = (
        "__decoder",
        "__kernel_dim",
        "__mapping",
        "__optimizer",
        "__out_dim",
        "__projection_kv",
        "__projection_out",
        "__projection_q",
        "__table_feature",
        "__table_key",
        "__tables",
    )

    class Args(TypedDict, total=False):
        n_head: int
        feedforward_multiplier: int
        dropout: float
        activation: Literal["gelu", "relu"]

    def __init__(
        self, *, out_dim: int = 32, kernel_dim: int = 32, **kwargs: Unpack[Args]
    ) -> None:
        super().__init__()

        if out_dim < 1 or kernel_dim < 1:
            msg = "Invalid dimensions: must be strictly positive."
            raise ValueError(msg)

        self.__kernel_dim = kernel_dim
        self.__out_dim = out_dim

        self.__table_key = EmbeddingTable(dim=self.__kernel_dim)
        self.__table_feature = EmbeddingTable(dim=self.__kernel_dim)
        self.__tables = nn.ModuleDict()
        self.__mapping: MutableBidirectionalMapping[str, int] = bidict()

        self.__projection_q = nn.Linear(self.__kernel_dim * 2, self.__kernel_dim)
        self.__projection_kv = nn.Linear(
            self.__kernel_dim + self.__out_dim, self.__kernel_dim
        )

        self.__decoder = nn.TransformerDecoderLayer(
            d_model=self.__kernel_dim,
            nhead=kwargs.get("n_head", 1),
            dim_feedforward=kwargs.get("feedforward_multiplier", 2) * self.__kernel_dim,
            dropout=kwargs.get("dropout", 0.0),
            activation=kwargs.get("activation", "gelu"),
            norm_first=True,
            batch_first=True,
        )

        self.__projection_out = nn.Linear(self.__kernel_dim, self.__out_dim)
        self.__optimizer: torch.optim.Optimizer | None = None

    @override
    def forward(self, tokens: Iterable[Token]) -> torch.Tensor:
        """Return a tensor with each token embedded."""
        return torch.stack([self.embed(token) for token in tokens])

    def embed(self, token: Token) -> torch.Tensor:
        """Embed a token."""
        if token.key not in self.__mapping:
            table = EmbeddingTable(dim=self.__kernel_dim)
            if self.__optimizer is not None:
                table.bind_optimizer(self.__optimizer)

            self.__mapping[token.key] = new_index = len(self.__mapping)
            self.__tables[str(new_index)] = table

        query = self.__projection_q(
            torch.cat(
                (
                    self.__table_key(token.key),
                    self.__tables[str(self.__mapping[token.key])](token.value),
                ),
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

    @property
    def out_dim(self) -> int:
        """The final embedding's dimension."""
        return self.__out_dim

    @property
    def kernel_dim(self) -> int:
        """The internal embeddings' dimension."""
        return self.__kernel_dim

    def bind_optimizer(self, optimizer: torch.optim.Optimizer) -> Self:
        """Bind an optimizer to the embedding tables to allow the embedder to grow."""
        self.__table_feature.bind_optimizer(optimizer)
        self.__table_key.bind_optimizer(optimizer)

        for table in self.__tables.values():
            if isinstance(table, EmbeddingTable):
                table.bind_optimizer(optimizer)

        self.__optimizer = optimizer

        return self
