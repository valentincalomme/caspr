from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from pydantic import Field

from ._base import CASPrBaseModel
from ._feature import Feature

if TYPE_CHECKING:
    from collections.abc import Iterable


class Token(CASPrBaseModel):
    """Building block for CASPr.

    A token is key-value pair.
    """

    key: Annotated[
        str,
        Field(
            description="Token's key. Distinguishes tokens with identical values.",
            default="",
            examples=["", "Task", "Language", "Span"],
        ),
    ]

    value: Annotated[
        str,
        Field(
            description="Token value used to index embeddings.",
            default="",
            examples=["", "a", "EN", "sentiment_analysis", "<EOS>"],
        ),
    ]

    features: Annotated[
        frozenset[Feature],
        Field(
            description="Token's features, may be empty, may be recursive.",
            default_factory=frozenset,
            examples=[frozenset()],
        ),
    ]

    def __init__(
        self,
        value: str | None = None,
        *,
        key: str | None = None,
        features: Iterable[Feature] | None = None,
    ) -> None:
        super().__init__(
            **{
                k: v
                for k, v in {
                    "key": key,
                    "value": value,
                    "features": frozenset(features or ()),
                }.items()
                if v is not None
            }
        )

    @property
    def depth(self) -> int:
        """Maximum feature nesting depth. Ideally kept low."""
        return (
            0
            if len(self.features) == 0
            else (1 + max(feature.token.depth for feature in self.features))
        )

    def augment(self, features: Iterable[Feature] = []) -> Token:
        """Create a new token with additional features."""
        return Token(
            key=self.key, value=self.value, features=self.features.union(features)
        )

    def prune(self, depth: int = 0) -> Token:
        """Prune features to at most `depth` levels. `depth=0` removes all features."""
        return Token(
            key=self.key,
            value=self.value,
            features=(
                Feature(
                    role=feature.role,
                    polarity=feature.polarity,
                    token=feature.token.prune(depth - 1),
                )
                for feature in self.features
            )
            if depth > 0
            else frozenset(),
        )


Feature.model_rebuild()
