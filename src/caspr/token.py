from __future__ import annotations

from collections.abc import Collection
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field


class Token(BaseModel, frozen=True, strict=True, arbitrary_types_allowed=True):
    """Tokens are used to represent inputs, tasks, targets, and features."""

    key: str = Field(min_length=1, max_length=255)
    value: str = Field(min_length=1, max_length=255)
    length: Annotated[int, Field(ge=0)] = 0
    features: Annotated[
        Collection[Feature],
        BeforeValidator(frozenset),
    ] = Field(default_factory=frozenset)


class Feature(BaseModel, frozen=True, strict=True):
    """Features are used to enrich tokens."""

    key: str = Field(min_length=1, max_length=255)
    value: Token
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
