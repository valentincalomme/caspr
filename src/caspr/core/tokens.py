"""Tokens and features, the one building block of CASPr.

Spec: specs/core/tokens.md
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import override

type Said = Token | Feature | Sequence[Token | Feature]
type Features = Mapping[str, Said] | Said


@dataclass(frozen=True, init=False)
class Token:
    """A key that says what kind of thing it is, a value that says which one, and what is known about it."""

    key: str
    value: str
    features: tuple[Feature, ...]

    def __init__(self, /, *, features: Features = (), **pair: str) -> None:
        """Take one key with its value, such as `Token(language="dutch")`.

        Features are a dictionary from roles to tokens. Without a dictionary the role is `has_property`. Only a feature
        with a polarity or a weight needs `Feature`.
        """
        if len(pair) != 1:
            msg = f'a token is one key with one value, such as Token(language="dutch"), got {pair}'
            raise ValueError(msg)
        [(key, value)] = pair.items()
        if not key or not value:
            msg = f"a token needs a key and a value, got '{key}:{value}'"
            raise ValueError(msg)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "features", tuple(_read(features)))

    def with_features(self, features: Features) -> Token:
        """Return the same token with these features, in place of those it had."""
        return Key(self.key)(self.value, features=features)

    @override
    def __str__(self) -> str:
        """Write the token as in the thesis, without its features."""
        return f"{self.key}:{self.value}"


@dataclass(frozen=True)
class Key:
    """A token with only the key filled in. After `language = Key("language")`, `language("dutch")` is a token."""

    name: str

    def __post_init__(self) -> None:
        """Refuse the one name that already means something else in `Token(...)`."""
        if self.name == "features":
            msg = "'features' can't be a key, because it is where the features of a token go"
            raise ValueError(msg)

    def __call__(self, value: str, *, features: Features = ()) -> Token:
        """Fill in the value."""
        return Token(features=features, **{self.name: value})


@dataclass(frozen=True)
class Feature:
    """A link to another token. The role says how the two are related."""

    token: Token
    _: KW_ONLY
    role: Token = field(default_factory=lambda: Token(role="has_property"))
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


def read_token(text: str) -> Token:
    """Read a token as it is written in the thesis and in files, such as `language:dutch`."""
    key, _, value = text.partition(":")
    return Key(key)(value)


def _read(features: Features) -> Iterator[Feature]:
    """Go through the features one by one, each with its role."""
    if isinstance(features, Mapping):
        for name, said in features.items():
            yield from (replace(feature, role=Token(role=name)) for feature in _read(said))
    elif isinstance(features, Token):
        yield Feature(features)
    elif isinstance(features, Feature):
        yield features
    else:
        for one in features:
            yield from _read(one)
