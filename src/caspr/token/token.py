from __future__ import annotations

from typing import TYPE_CHECKING, Final, ReadOnly, Self, TypedDict, Unpack, override

if TYPE_CHECKING:
    from collections.abc import Iterable, Set

    from caspr.token import Feature


class Token:
    """A token can represent inputs, targets, tasks, or even a feature's value."""

    class Fields(TypedDict, total=False):
        """Token fields."""

        value: ReadOnly[str]
        key: ReadOnly[str]
        features: ReadOnly[Set[Feature]]

    __slots__ = ("__fields",)

    __fields: Final[Fields]
    """Instance variable holding the token's fields"""

    __frozen: Fields = Fields()
    """Class variable holding the frozen values of the fields."""

    @classmethod
    def frozen_fields(cls) -> Fields:
        """Fields frozen at the class level."""
        return cls.__frozen

    def __init__(
        self,
        value: str | None = None,
        *,
        key: str | None = None,
        features: Set[Feature] | None = None,
    ) -> None:
        """Create a token."""
        self.__fields = Token.build_fields(value=value, key=key, features=features)

        if clashes := set(self.fields).intersection(self.__frozen):
            msg = f"Values provided for frozen fields: {', '.join(sorted(clashes))}."
            raise ValueError(msg)

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}"
            f"[value='{self.value}', "
            f"key='{self.key}', "
            f"{len(self.features)} features]"
        )

    @override
    @classmethod
    def __init_subclass__(
        cls,
        *,
        key: str | None = None,
        value: str | None = None,
        features: Set[Feature] | None = None,
        **kwargs: object,
    ) -> None:
        """Allows setting class-level attributes using class arguments."""
        super().__init_subclass__(**kwargs)

        frozen = Token.build_fields(value=value, key=key, features=features)

        if clashes := set(frozen).intersection(inherited := cls.__frozen.copy()):
            msg = f"Attempted to freeze already frozen fields: {', '.join(clashes)}"
            raise ValueError(msg)

        cls.__frozen = {**inherited, **frozen}

    @override
    def __hash__(self) -> int:
        cfg = (self.value, self.key, frozenset(hash(f.token) for f in self.features))
        return hash(cfg)

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other, Token) and (self.fields == other.fields)

    @property
    def fields(self) -> Fields:
        """The token's fields."""
        return self.__fields

    @property
    def key(self) -> str:
        """Token key. Distinguishes identical `Token.value`."""
        return self.fields.get("key", self.__frozen.get("key", ""))

    @property
    def value(self) -> str:
        """Token value used to index embeddings. Ideally descriptive, may be empty."""
        return self.fields.get("value", self.__frozen.get("value", ""))

    @property
    def features(self) -> Set[Feature]:
        """Token features. May be empty. Features can themselves have features."""
        return self.fields.get("features", self.__frozen.get("features", set()))

    @property
    def depth(self) -> int:
        """Maximum feature nesting depth. Ideally kept low."""
        if len(self.features) == 0:
            return 0
        return 1 + max(feature.token.depth for feature in self.features)

    def update(self, **fields: Unpack[Fields]) -> Self:
        """Update the fields of the token."""
        return type(self)(
            value=fields.get("value", self.fields.get("value")),
            key=fields.get("key", self.fields.get("key")),
            features=fields.get("features", self.fields.get("features")),
        )

    def add(self, features: Iterable[Feature]) -> Self:
        """Create a new token with the additional features."""
        return self.update(features=set(features).union(self.features))

    def prune(self, depth: int, *, _current_depth: int = 0) -> Self:
        """Prune features to at most `depth` levels. `depth=0` removes all features."""
        if depth < 0:
            msg = f"Depth must be positive when pruning, instead got: {depth=}."
            raise ValueError(msg)

        return self.update(
            features={
                f.update(token=f.token.prune(depth, _current_depth=_current_depth + 1))
                for f in self.features
            }
            if depth > _current_depth
            else set()
        )

    @staticmethod
    def build_fields(
        *,
        value: str | None = None,
        key: str | None = None,
        features: Set[Feature] | None = None,
    ) -> Fields:
        """Build a Fields dictionary by filtering the null values."""
        empty = Token.Fields()
        return {
            **(Token.Fields(value=value) if value is not None else empty),
            **(Token.Fields(key=key) if key is not None else empty),
            **(Token.Fields(features=features) if features is not None else empty),
        }
