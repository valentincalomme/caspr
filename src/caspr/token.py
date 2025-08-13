from __future__ import annotations

from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Self, TypedDict, Unpack, override

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Set as AbstractSet


class Token:
    """A token can represent inputs, targets, tasks, or even a feature's value."""

    __slots__ = ("fields",)

    class Fields(TypedDict, total=False):
        """Token fields."""

        value: str
        key: str
        features: AbstractSet[Feature]

    frozen = Fields()
    """Fields whose value is set at the class level."""

    def __init__(
        self,
        value: str | None = None,
        *,
        key: str | None = None,
        features: AbstractSet[Feature] | None = None,
    ) -> None:
        """Create a token."""
        if clashes := {
            name
            for name, conflict in {
                "key": key is not None and key != self.frozen.get("key", key),
                "value": value != self.frozen.get("value", value) and value is not None,
                "features": features != self.frozen.get("features", features)
                and features is not None,
            }.items()
            if conflict
        }:
            msg = f"Attempted to override frozen fields: {', '.join(sorted(clashes))}."
            raise ValueError(msg)

        self.fields = Token.Fields()

        if key is not None:
            self.fields["key"] = key
        if value is not None:
            self.fields["value"] = value
        if features is not None:
            self.add(features)

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}"
            f"[value='{self.value}', "
            f"key='{self.key}', "
            f"{len(self.features)} features]"
        )

    @override
    def __init_subclass__(
        cls,
        **frozen_fields: Unpack[Fields],
    ) -> None:
        """Allows setting class-level attributes using class arguments.

        NOTE: As a rule-of-thumb, subclasses may only restrict class-level settings.
        """
        inherited = cls.frozen.copy()
        if clashes := set(frozen_fields).intersection(inherited):
            msg = f"Attempted to freeze already frozen fields: {', '.join(clashes)}"
            raise ValueError(msg)

        inherited.update(frozen_fields)
        cls.frozen = inherited

    @override
    def __hash__(self) -> int:
        return hash((
            self.value,
            self.key,
            frozenset(hash(f.token) for f in self.features),
        ))

    @override
    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Token):
            return False
        return hash(self) == hash(other)

    @property
    def key(self) -> str:
        """Token key. Distinguishes identical `Token.value`."""
        return self.frozen.get("key", self.fields.get("key")) or ""

    @property
    def value(self) -> str:
        """Token value used to index embeddings. Ideally descriptive, may be empty."""
        return self.frozen.get("value", self.fields.get("value")) or ""

    @property
    def features(self) -> AbstractSet[Feature]:
        """Token features. May be empty. Features can themselves have features."""
        return self.frozen.get("features", self.fields.get("features")) or set()

    @property
    def depth(self) -> int:
        """Maximum feature nesting depth. Ideally kept low."""
        if len(self.features) == 0:
            return 0

        return 1 + max(feature.token.depth for feature in self.features)

    def add(self, features: Iterable[Feature]) -> Self:
        """Add features to the token."""
        self.fields["features"] = set(features).union(self.features)
        return self

    def prune(self, depth: int, *, _current_depth: int = 0) -> Self:
        """Prune features to at most `depth` levels. `depth=0` removes all features."""
        if depth < 0:
            msg = f"Invalid {depth=}. Must be positive."
            raise ValueError(msg)

        if _current_depth < depth:
            for feature in self.features:
                feature.token.prune(depth=depth, _current_depth=_current_depth + 1)

        if _current_depth == depth:
            self.fields.pop("features")

        return self


class Feature:
    """A feature is an abstract token with a feature name and a weight."""

    __slots__ = ("fields",)

    class Fields(TypedDict, total=False):
        """Feature fields."""

        name: str
        token: Token
        weight: float

    frozen = Fields()
    """Fields whose value is set at the class level."""

    def __init__(
        self,
        token: Token | None = None,
        *,
        name: str | None = None,
        weight: float | None = None,
    ) -> None:
        if conflicts := {
            "name": name != self.frozen.get("name", name),
            "token": token != self.frozen.get("token", token),
            "weight": weight != self.frozen.get("weight", weight),
        }:
            msg = f"Attempted to override frozen fields: {', '.join(conflicts)}."
            raise ValueError(msg)

        self.fields = Feature.Fields()

        if name is not None:
            self.fields["name"] = name
        if token is not None:
            self.fields["token"] = token
        if weight is not None:
            self.fields["weight"] = weight

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}"
            f"[name='{self.name}', "
            f"{self.token}, "
            f"weight='{self.weight}']"
        )

    @property
    def name(self) -> str:
        """Feature name. Defaults to `token.key`."""
        return self.frozen.get("name", self.fields.get("name", self.token.key))

    @property
    def token(self) -> Token:
        """The feature's 'value' represented by a token."""
        return self.frozen.get("token", self.fields.get("token", Token()))

    @property
    def weight(self) -> float:
        """Non-negative weight. Defaults to 1.0."""
        return self.frozen.get("weight", self.fields.get("weight", 1.0))

    @override
    def __hash__(self) -> int:
        return hash((self.name, self.weight, hash(self.token)))

    @override
    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Feature):
            return False
        return hash(self) == hash(other)


if __name__ == "__main__":
    # Example usage
    # ruff: noqa: S101

    Token()  # Empty tokens are valid

    # value can be passed with or without a keyword argument
    a = Token("Hello")
    b = Token(value="Hello")
    assert a == b

    class Task(Token, key="TASK"):
        """Task token."""

        def __init__(
            self, value: str, *, features: AbstractSet[Feature] | None = None
        ) -> None:
            super().__init__(value=value, features=features)

    class SentimentAnalysis(Task, value="Sentiment Analysis"):
        """Sentiment analysis."""
