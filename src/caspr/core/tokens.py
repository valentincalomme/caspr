"""Tokens and features, the one building block of CASPr.

Spec: specs/core/tokens.md
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import NamedTuple, TypeIs, override

type One = Token | str | Feature | tuple[Feature, float]
type Said = One | Sequence[One]
type Features = Mapping[str, Said] | Said


@dataclass(frozen=True, init=False)
class Token:
    """A key that says what kind of thing it is, a value that says which one, and what is known about it."""

    key: str
    value: str
    features: tuple[Weighted, ...]

    def __init__(self, text: str | None = None, /, *, features: Features = (), **pair: str) -> None:
        """Take one key with its value, as `Token(language="dutch")` or as `Token("language:dutch")`.

        In a text the first colon splits, so a value can hold colons. A token in the features can be a text too.
        Features are a dictionary from roles to tokens. Without a dictionary the role is `has_property`. Only a feature
        with a polarity or a weight needs `Feature`, with the weight beside it: `(Feature(german), 0.8)`. They are kept
        as pairs of a feature and its weight. The methods below add features one by one.
        """
        if text is not None and not pair:
            key, _, value = text.partition(":")
            pair = {key: value}
        elif text is not None:
            pair = {"a text": text, **pair}  # two tokens in one, which is refused below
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

    def feature(
        self, role: str, token: Token | str | None = None, /, *, polarity: float = 1, weight: float = 1, **pair: str
    ) -> Token:
        """Return this token with one more feature. What it points to is a token, a text, or a key with its value.

        A key called `polarity` or `weight` needs one of the first two.
        """
        if isinstance(token, Token) and pair:
            msg = f"a feature points to one token, got '{token}' and {pair}"
            raise ValueError(msg)
        target = token if isinstance(token, Token) else Token(token, **pair)
        added = Weighted(Feature(target, role=Token(role=role), polarity=polarity), weight)
        return self.with_features((*self.features, added))

    def has_property(
        self, token: Token | str | None = None, /, *, polarity: float = 1, weight: float = 1, **pair: str
    ) -> Token:
        """Say what holds for this token."""
        return self.feature("has_property", token, polarity=polarity, weight=weight, **pair)

    def is_a(
        self, token: Token | str | None = None, /, *, polarity: float = 1, weight: float = 1, **pair: str
    ) -> Token:
        """Say what kind of thing this is."""
        return self.feature("is_a", token, polarity=polarity, weight=weight, **pair)

    def part_of(
        self, token: Token | str | None = None, /, *, polarity: float = 1, weight: float = 1, **pair: str
    ) -> Token:
        """Say what this belongs to."""
        return self.feature("part_of", token, polarity=polarity, weight=weight, **pair)

    def similar_to(
        self, token: Token | str | None = None, /, *, polarity: float = 1, weight: float = 1, **pair: str
    ) -> Token:
        """Say what this is like. The weight says how much, compared with other similar things."""
        return self.feature("similar_to", token, polarity=polarity, weight=weight, **pair)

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
    """A link to another token. The role says how the two are related.

    A weight is not part of it. It only means something next to the other features of the same token.
    """

    token: Token
    _: KW_ONLY
    role: Token = field(default_factory=lambda: Token(role="has_property"))
    polarity: float = 1.0

    def __post_init__(self) -> None:
        """Refuse a role that isn't one, and a polarity outside its range."""
        if self.role.key != "role":
            msg = f"a role is a token with the key 'role', got '{self.role}'"
            raise ValueError(msg)
        if not -1 <= self.polarity <= 1:
            msg = f"a polarity lies between -1 and 1, got {self.polarity}"
            raise ValueError(msg)


class Weighted(NamedTuple):
    """A feature, and how much it counts compared with others of the same kind."""

    feature: Feature
    weight: float = 1.0


def _read(features: Features) -> Iterator[Weighted]:
    """Go through the features one by one, each with its role and its weight."""
    if isinstance(features, Mapping):
        for name, said in features.items():
            for feature, weight in _read(said):
                yield Weighted(replace(feature, role=Token(role=name)), weight)
    elif isinstance(features, Token | str):
        yield Weighted(Feature(Token(features) if isinstance(features, str) else features))
    elif isinstance(features, Feature):
        yield Weighted(features)
    elif _is_pair(features):
        feature, weight = features
        if not 0 <= weight < math.inf:
            msg = f"a weight is a finite number of 0 or more, got {weight}"
            raise ValueError(msg)
        yield Weighted(feature, weight)
    else:
        for one in features:
            yield from _read(one)


def _is_pair(said: Sequence[One] | tuple[Feature, float]) -> TypeIs[tuple[Feature, float]]:
    return isinstance(said, tuple) and len(said) == 2 and isinstance(said[1], int | float)  # noqa: PLR2004, a pair
