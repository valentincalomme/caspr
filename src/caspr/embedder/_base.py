from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple, TypedDict, Unpack, cast, override

from torch import cat, nn, stack

from caspr.utils.mixins import DynamicModuleMixin

from ._bank import EmbeddingBank

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

    from caspr.token import Feature, Token


class Embedder(DynamicModuleMixin):
    """Embedder combining a token's key, value and features with a transformer layer."""

    __slots__ = (
        "__attention",
        "__bank",
        "__dimensions",
        "__optimizer",
        "__projections",
    )

    def __init__(
        self,
        *,
        kernel_dim: int = 32,
        out_dim: int = 32,
        decoder_dim: int | None = None,
        **kwargs: Unpack[TransformerArgs],
    ) -> None:
        super().__init__()

        if any(d < 1 for d in (kernel_dim, out_dim, decoder_dim) if d is not None):
            msg = "Invalid dimensions: must be strictly positive."
            raise ValueError(msg)

        self.__dimensions = self.Dimensions(
            kernel=kernel_dim, output=out_dim, decoder=decoder_dim or 2 * kernel_dim
        )
        self.__projections = self.Projections(self.dimensions)

        self.__bank = (
            EmbeddingBank(dim=self.dimensions.kernel)
            .add(key="token.key")
            .add(key="feature.role")
        )

        self.__attention = nn.TransformerDecoderLayer(
            d_model=self.dimensions.decoder,
            nhead=kwargs.get("n_head", 1),
            dim_feedforward=kwargs.get("feedforward_multiplier", 2)
            * self.dimensions.decoder,
            dropout=kwargs.get("dropout", 0.0),
            activation=kwargs.get("activation", "gelu"),
            norm_first=True,
            batch_first=True,
        )

    @property
    def attention(self) -> nn.TransformerDecoderLayer:
        """Attention layer used to fuse features to the token embedding."""
        return self.__attention

    @property
    def projections(self) -> Projections:
        """Projections used throughout the embedder."""
        return self.__projections

    @property
    def dimensions(self) -> Dimensions:
        """Dimensions used throughout the embedder."""
        return self.__dimensions

    @property
    def bank(self) -> EmbeddingBank:
        """Embedding bank used by the embedder."""
        return self.__bank

    @override
    def forward(self, tokens: Iterable[Token]) -> Tensor:
        """Return a tensor with each token embedded."""
        return stack([self.embed(token) for token in tokens])

    def embed(self, token: Token) -> Tensor:
        """Embed a token recursively using a transformer."""
        token_embedding = self.embed_token(token)

        if len(token.features) > 0:
            token_embedding = token_embedding.clone() + (
                self.attention(
                    tgt=token_embedding.unsqueeze(0).unsqueeze(0),
                    memory=self.embed_features(token.features).unsqueeze(0),
                )[:, 0, :].squeeze(0)
            )

        return cast("Tensor", self.projections.output(token_embedding))

    def embed_key(self, token: Token) -> Tensor:
        """Get the kernel embedding for the token's key."""
        return cast("Tensor", self.bank(key="token.key", value=token.key))

    def embed_value(self, token: Token) -> Tensor:
        """Get the kernel embedding for the token's value."""
        return cast("Tensor", self.bank(key=token.key, value=token.value))

    def embed_feature_role(self, feature: Feature) -> Tensor:
        """Get the kernel embedding for a feature's role."""
        return cast("Tensor", self.bank(key="feature.role", value=feature.role))

    def embed_token(self, token: Token) -> Tensor:
        """Embed the token onto the decoder space by concatenating the key and value."""
        token_kernel = cat((self.embed_key(token), self.embed_value(token)))
        return cast("Tensor", self.projections.token(token_kernel))

    def embed_features(self, features: Iterable[Feature]) -> Tensor:
        """Embed the feature by combining the feature role with its own token."""
        return cast(
            "Tensor",
            self.projections.feature(
                stack(
                    [
                        cat(
                            (
                                self.embed_feature_role(feature),
                                # recursively embed the feature's token
                                self.embed(feature.token),
                            )
                        )
                        for feature in features
                    ]
                )
            ),
        )

    class Dimensions(NamedTuple):
        """Dimensions used across the embedder."""

        kernel: int
        """The dimension of the kernel embeddings."""

        output: int
        """The desired dimension of the final embedding."""

        decoder: int
        """The internal dimension used within the transformer."""

    class Projections(nn.Module):
        """Dimensions used in the moduel."""

        __slots__ = ("__feature", "__output", "__token")

        @property
        def token(self) -> nn.Module:
            """Projects the token's key and value embeddings into the decoder space."""
            return self.__token

        @property
        def output(self) -> nn.Module:
            """Projects the decoder's output onto the final embedding space.."""
            return self.__output

        @property
        def feature(self) -> nn.Module:
            """Projects the feature embeddings into the decoder space."""
            return self.__feature

        def __init__(self, dimensions: Embedder.Dimensions) -> None:
            super().__init__()

            self.__token = nn.Sequential(
                # token.key + token.value -> decoder target
                nn.Linear(dimensions.kernel + dimensions.kernel, dimensions.decoder),
                nn.LayerNorm(dimensions.decoder),
                nn.GELU(),
            )

            self.__feature = nn.Sequential(
                # feature.role + feature * feature.polarity -> decoder memory
                nn.Linear(dimensions.kernel + dimensions.output, dimensions.decoder),
                nn.LayerNorm(dimensions.decoder),
                nn.GELU(),
            )

            self.__output = nn.Sequential(
                # decoder output -> final embedding
                nn.Linear(dimensions.decoder, dimensions.output),
                nn.LayerNorm(dimensions.output),
                nn.GELU(),
            )

    class TransformerArgs(TypedDict, total=False):
        """Arguments used to initialize the embedder."""

        n_head: int
        """The number of heads used by the transformer layer."""

        feedforward_multiplier: int
        """The multiplier used in the feedforward network of the transformer layer."""

        dropout: float
        """The dropout used in the transformer layer."""

        activation: Literal["gelu", "relu"]
        """The activation used in the in the transformer layer."""
