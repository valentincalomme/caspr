from __future__ import annotations

from typing import TYPE_CHECKING, Self, TypedDict, cast, override

if TYPE_CHECKING:
    from collections.abc import Iterable, Set

    from caspr.feature import Feature


class Token:
    """A token can represent inputs, targets, tasks, or even a feature's value."""

    __slots__ = ("fields",)

    class Fields(TypedDict, total=False):
        """Token fields."""

        value: str
        key: str
        features: Set[Feature]

    frozen = Fields()
    """Fields whose value is set at the class level. Allowed to be empty."""

    def __init__(
        self,
        value: str | None = None,
        *,
        key: str | None = None,
        features: Set[Feature] | None = None,
    ) -> None:
        """Create a token."""
        self.fields = cast(
            "Token.Fields",
            {
                k: v
                for k, v in {"key": key, "value": value, "features": features}.items()
                if v is not None
            },
        )
        if clashes := set(self.frozen).intersection(self.fields):
            msg = f"Attempted to override frozen fields: {', '.join(sorted(clashes))}."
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
        """Allows setting class-level attributes using class arguments.

        NOTE: As a rule-of-thumb, subclasses may only restrict class-level settings.
        """
        super().__init_subclass__(**kwargs)

        frozen = cast(
            "Token.Fields",
            {
                k: v
                for k, v in {"key": key, "value": value, "features": features}.items()
                if v is not None
            },
        )

        if clashes := set(frozen).intersection(inherited := cls.frozen.copy()):
            msg = f"Attempted to freeze already frozen fields: {', '.join(clashes)}"
            raise ValueError(msg)

        inherited.update(frozen)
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
        return self.frozen.get("key", self.fields.get("key", ""))

    @property
    def value(self) -> str:
        """Token value used to index embeddings. Ideally descriptive, may be empty."""
        return self.frozen.get("value", self.fields.get("value", ""))

    @property
    def features(self) -> Set[Feature]:
        """Token features. May be empty. Features can themselves have features."""
        return self.frozen.get("features", self.fields.get("features", set()))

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
