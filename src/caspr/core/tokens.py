"""Tokens and features, the one building block of CASPr.

Spec: specs/core/tokens.md
"""

import math
from dataclasses import dataclass
from typing import Self, override


@dataclass(frozen=True, kw_only=True)
class Token:
    """A key that says what kind of thing it is, a value that says which one, and what is known about it."""

    key: str
    value: str
    features: tuple[Feature, ...] = ()

    def __post_init__(self) -> None:
        """Refuse a token without a key or a value."""
        if not self.key or not self.value:
            msg = f"a token needs a key and a value, got '{self.key}:{self.value}'"
            raise ValueError(msg)

    @classmethod
    def of(cls, text: str, *features: Feature) -> Self:
        """Read a token as it is written in the thesis, such as `language:dutch`."""
        key, _, value = text.partition(":")
        return cls(key=key, value=value, features=features)

    @override
    def __str__(self) -> str:
        """Write the token as in the thesis, without its features."""
        return f"{self.key}:{self.value}"


@dataclass(frozen=True, kw_only=True)
class Feature:
    """A link to another token. The role says how the two are related."""

    role: Token
    token: Token
    polarity: float = 1.0
    weight: float = 1.0

    def __post_init__(self) -> None:
        """Refuse a role that isn't one, and numbers outside their range."""
        if self.role.key != "role":
            msg = f"a role is a token with the key 'role', got '{self.role}'"
            raise ValueError(msg)
        if not -1 <= self.polarity <= 1:
            msg = f"a polarity lies between -1 and 1, got {self.polarity}"
            raise ValueError(msg)
        if not 0 <= self.weight < math.inf:
            msg = f"a weight is a finite number of 0 or more, got {self.weight}"
            raise ValueError(msg)
