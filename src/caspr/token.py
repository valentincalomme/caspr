from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, final

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Iterable


@final
class Token(BaseModel):
    """Building block for CASPr.

    A token is key-value pair.
    """

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", validate_default=True
    )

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


class Feature(BaseModel):
    """A feature is an abstract token with a feature role and a polarity."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", validate_default=True
    )

    token: Annotated[
        Token,
        Field(description="Token's features. May be empty, may be recursive."),
    ]

    role: Annotated[
        str,
        Field(
            description="Feature's role, defaults to the token's key.",
            default_factory=lambda data: data["token"].key,
            examples=["Target", "Case", "Alphabet", "Character Type"],
        ),
    ]

    polarity: Annotated[
        float,
        Field(
            description="Feature's polarity, may be negative.",
            default=1.0,
            ge=-1.0,
            le=1.0,
            examples=[1.0, -1.0, 0.0],
        ),
    ]

    def __init__(
        self, token: Token, *, role: str | None = None, polarity: float | None = None
    ) -> None:
        super().__init__(
            **{
                key: value
                for key, value in {
                    "token": token,
                    "role": role,
                    "polarity": polarity,
                }.items()
                if value is not None
            }
        )
