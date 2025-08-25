from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, final

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Iterable


@final
class Token(BaseModel):
    """Building block for CASPr."""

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
        super().__init__(**{
            k: v
            for k, v in {
                "key": key,
                "value": value,
                "features": frozenset(features or ()),
            }.items()
            if v is not None
        })

    @property
    def signature(self) -> tuple[str, str]:
        """Tokens with the same signature represent the same thing."""
        return (self.key, self.value)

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
                    name=feature.name,
                    weight=feature.weight,
                    token=feature.token.prune(depth - 1),
                )
                for feature in self.features
            )
            if depth > 0
            else set(),
        )


class Feature(BaseModel):
    """A feature is an abstract token with a feature name and a weight."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", validate_default=True
    )

    token: Annotated[
        Token,
        Field(description="Token's features. May be empty, may be recursive."),
    ]

    name: Annotated[
        str,
        Field(
            description="Feature's name, defaults to the token's key.",
            default_factory=lambda data: data["token"].key,
            examples=["Target", "Case", "Alphabet", "Character Type"],
        ),
    ]

    weight: Annotated[
        float,
        Field(
            description="Feature's weight, may be negative.",
            default=1.0,
            ge=0.0,
            le=1.0,
            examples=[1.0, 0.0, 0.5],
        ),
    ]

    @property
    def signature(self) -> tuple[str, str]:
        """A feature's signature is a sort of key for the feature."""
        return (self.name, self.token.key)

    def __init__(
        self, token: Token, *, name: str | None = None, weight: float | None = None
    ) -> None:
        super().__init__(**{
            key: value
            for key, value in {
                "token": token,
                "name": name,
                "weight": weight,
            }.items()
            if value is not None
        })
