from typing import Literal, Self, TypedDict, Unpack, override

import torch
from torch import nn

from caspr.embedder._base import Embedder
from caspr.embedder._table import EmbeddingTable
from caspr.token import Token


class TransformerEmbedder(Embedder):
    """Embedder combining a token's key, value and features with a transformer layer."""

    __slots__ = (
        "__decoder",
        "__kernel_dim",
        "__optimizer",
        "__out_dim",
        "__projection_kv",
        "__projection_out",
        "__projection_q",
        "__table_feature",
        "__table_key",
        "__tables",
    )

    class KwArgs(TypedDict, total=False):
        n_head: int
        feedforward_multiplier: int
        dropout: float
        activation: Literal["gelu", "relu"]

    def __init__(
        self, *, out_dim: int = 32, kernel_dim: int = 32, **kwargs: Unpack[KwArgs]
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

    @property
    @override
    def out_dim(self) -> int:
        """The final embedding's dimension."""
        return self.__out_dim

    @override
    def embed(self, token: Token) -> torch.Tensor:
        """Embed a token."""
        if token.key not in self.__tables:
            table = EmbeddingTable(dim=self.__kernel_dim)
            if self.__optimizer is not None:
                table.bind_optimizer(self.__optimizer)
            self.__tables[token.key] = table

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

    def bind_optimizer(self, optimizer: torch.optim.Optimizer) -> Self:
        """Binds an optimizer to the embedder."""
        # Bind all existing embedding tables.
        self.__table_feature.bind_optimizer(optimizer)
        self.__table_key.bind_optimizer(optimizer)
        self.__tables.update({
            key: table.bind_optimizer(optimizer)
            for key, table in self.__tables.items()
            if isinstance(table, EmbeddingTable)
        })

        # Store it to be able to bind new tables at run-time in the `embed` method.
        self.__optimizer = optimizer

        return self
