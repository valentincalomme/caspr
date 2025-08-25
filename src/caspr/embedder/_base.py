from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple, TypedDict, Unpack, cast, override

import torch
from bidict import bidict
from torch import nn

from ._mixins import DynamicModule
from ._table import EmbeddingTable

if TYPE_CHECKING:
    from collections.abc import Iterable

    from bidict import MutableBidirectionalMapping

    from caspr.token import Feature, Token


class Embedder(DynamicModule):
    """Embedder combining a token's key, value and features with a transformer layer."""

    __slots__ = ("__kernel_dim", "__mapping", "__modules", "__optimizer", "__out_dim")

    def __init__(
        self, *, out_dim: int = 32, kernel_dim: int = 32, **kwargs: Unpack[InitArgs]
    ) -> None:
        super().__init__()

        if out_dim < 1 or kernel_dim < 1:
            msg = "Invalid dimensions: must be strictly positive."
            raise ValueError(msg)

        self.__kernel_dim = kernel_dim
        self.__out_dim = out_dim
        self.__mapping: MutableBidirectionalMapping[str, str] = bidict()

        decoder_dim = kwargs.get("decoder_dim", 2 * kernel_dim)

        self.__submodules = self.Submodules(
            key_table=EmbeddingTable(dim=kernel_dim),
            feature_table=EmbeddingTable(dim=kernel_dim),
            value_tables=nn.ModuleDict(),
            target_projection=nn.Linear(kernel_dim * 2, decoder_dim),
            memory_projection=nn.Linear(kernel_dim + out_dim, decoder_dim),
            decoder=nn.TransformerDecoderLayer(
                d_model=decoder_dim,
                nhead=kwargs.get("n_head", 1),
                dim_feedforward=kwargs.get("feedforward_multiplier", 2) * decoder_dim,
                dropout=kwargs.get("dropout", 0.0),
                activation=kwargs.get("activation", "gelu"),
                norm_first=True,
                batch_first=True,
            ),
            output_projection=nn.Linear(decoder_dim, out_dim),
        )

        # manually register modules
        for name, submodule in self.__submodules._asdict().items():
            self.add_module(name, submodule)

    @property
    def out_dim(self) -> int:
        """The final embedding's dimension."""
        return self.__out_dim

    @property
    def kernel_dim(self) -> int:
        """The internal embeddings' dimension."""
        return self.__kernel_dim

    @override
    def forward(self, tokens: Iterable[Token]) -> torch.Tensor:
        """Return a tensor with each token embedded."""
        return torch.stack([self.embed(token) for token in tokens])

    def embed(self, token: Token) -> torch.Tensor:
        """Embed a token recursively using a transformer."""
        target = memory = self._get_target_embedding(token)

        if len(token.features) > 0:
            memory = torch.cat([target, self._get_feature_embeddings(token)], dim=1)

        return cast(
            "torch.Tensor",
            self.__submodules.output_projection(
                self.__submodules.decoder(tgt=target, memory=memory)[:, 0, :].squeeze(0)
            ),
        )

    def _embed_key(self, token: Token) -> torch.Tensor:
        """Get the kernel embedding for the token's key."""
        return cast("torch.Tensor", self.__submodules.key_table(token.key))

    def _embed_feature_name(self, feature: Feature) -> torch.Tensor:
        """Get the kernel embedding for a feature's name."""
        return cast("torch.Tensor", self.__submodules.feature_table(feature.name))

    def _embed_value(self, token: Token) -> torch.Tensor:
        """Get the kernel embedding for the token's value."""
        if (index := self.__mapping.get(token.key)) is None:
            index = self.__mapping.setdefault(token.key, str(len(self.__mapping)))
            table = EmbeddingTable(dim=self.kernel_dim)
            self.__submodules.value_tables[index] = table

            if self.optimizer is not None:
                self.bind_optimizer(self.optimizer)

        return cast("torch.Tensor", self.__submodules.value_tables[index](token.value))

    def _get_target_embedding(self, token: Token) -> torch.Tensor:
        """Compute the target embedding.

        - concatenate the token's key embedding with the token's value embedding
        - project that vector to the correct dimension using the projection layer
        - return a tensor of size [1 (batch) x 1 (sequence length) x self.kernel_dim]
        """
        return cast(
            "torch.Tensor",
            self.__submodules.target_projection(
                torch.cat((self._embed_key(token), self._embed_value(token)))
            )
            .unsqueeze(0)
            .unsqueeze(0),
        )

    def _get_feature_embeddings(self, token: Token) -> torch.Tensor:
        """Recursively compute the feature embeddings.

        - Concatenate the feature's name embedding with its scaled token's embedding.
        - Stack all of the feature embeddings together
        - Project them to the correct dimension using the projection layer
        - return a tensor of size [1 (batch) x len(token.features) x self.kernel_dim]
        """
        return cast(
            "torch.Tensor",
            self.__submodules.memory_projection(
                torch.stack([
                    torch.cat((
                        self._embed_feature_name(feature),
                        self.embed(feature.token) * feature.weight,
                    ))
                    for feature in token.features
                ])
            ).unsqueeze(0),
        )

    class InitArgs(TypedDict, total=False):
        """Arguments used to initialize the embedder."""

        decoder_dim: int
        """The dimension used internally by the transformer layer."""

        n_head: int
        """The number of heads used by the transformer layer."""

        feedforward_multiplier: int
        """The multiplier used in the feedforward network of the transformer layer."""

        dropout: float
        """The dropout used in the transformer layer."""

        activation: Literal["gelu", "relu"]
        """The activation used in the in the transformer layer."""

    class Submodules(NamedTuple):
        key_table: EmbeddingTable
        """Embedding table used to embed token keys."""

        feature_table: EmbeddingTable
        """Embedding table used to embed feature names."""

        value_tables: nn.ModuleDict
        """Embedding table used to embed feature names."""

        target_projection: nn.Linear
        """Projection used to generate the target embedding."""

        memory_projection: nn.Linear
        """Projection used to generate the memory embeddings."""

        decoder: nn.TransformerDecoderLayer
        """The transformer decoder layer."""

        output_projection: nn.Linear
        """The final projection to generate an embedding of the desired size."""
