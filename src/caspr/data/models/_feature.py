from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from pydantic import Field

from ._base import CASPrBaseModel

if TYPE_CHECKING:
    from ._token import Token


class Feature(CASPrBaseModel):
    """A feature is an abstract token with a feature role and a polarity."""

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
