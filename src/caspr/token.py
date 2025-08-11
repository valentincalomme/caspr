from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Self, TypedDict, override

from caspr.utils.mixins.fingerprint import FingerpintMixin

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Set as AbstractSet


class Token(FingerpintMixin):
    """A token can represent inputs, targets, tasks, or even a feature's value."""

    __slots__ = ("__features", "__key", "__value")

    class Fixed(TypedDict, total=False):
        """Class-level defaults.

        `total=False` makes all fields optional. Types are non-optional to enforce
        correct values when provided.
        """

        value: str
        key: str
        features: AbstractSet[Feature]

    __fixed_args__: Fixed | None = None
    """Dictionary containing class-level fixed attribute values. May be empty.

    NOTE: the value is optional to save memory in the event no fixed values are set.
    """

    def __init__(
        self,
        value: str,
        *,
        key: str | None = None,
        features: AbstractSet[Feature] | None = None,
    ) -> None:
        """Create a token.

        `value` is required. `key` and `features` are optional. If the class fixed a
        value, it overrides the argument and a warning is raised. Falsy values are
        stored as `None` to save memory.
        """
        fixed = self.__fixed_args__ or self.Fixed()

        if "value" in fixed:
            warnings.warn("Attempted to modify a fixed value.", stacklevel=2)
            value = fixed["value"]

        if key is not None and "key" in fixed:
            warnings.warn("Attempted to modify a fixed key.", stacklevel=2)
            key = fixed["key"]

        if features is not None and "features" in fixed:
            warnings.warn("Attempted to modify fixed features.", stacklevel=2)
            features = fixed["features"]

        self.__value = value if value != "" and value != fixed.get("value") else None
        self.__key = key if key != "" and key != fixed.get("key") else None
        self.__features = (
            features
            if features != set() and features != fixed.get("features")
            else None
        )

    @override
    def __init_subclass__(
        cls,
        *,
        value: str | None = None,
        key: str | None = None,
        features: AbstractSet[Feature] | None = None,
        **kwargs: dict[str, object],
    ) -> None:
        """Optionally fix class-level values for `key` and `features`.

        Trying to change a value already fixed by a superclass raises `ValueError`.
        """
        super().__init_subclass__(**kwargs)

        # Start from inherited fixed args without mutating the parent
        inherited = cls.Fixed(**(cls.__fixed_args__ or {}))
        # Collect only the arguments that were explicitly provided
        provided = cls.Fixed()

        if value is not None:
            provided["value"] = value
        if key is not None:
            provided["key"] = key
        if features is not None:
            provided["features"] = features

        # Detect any collisions with previously fixed keys
        if len(conflicts := set(inherited).intersection(provided)) > 0:
            names = ", ".join(sorted(conflicts))
            msg = f"{names} already fixed by a superclass"
            raise ValueError(msg)

        inherited.update(provided)
        cls.__fixed_args__ = inherited

    @property
    def key(self) -> str:
        """Token key.

        Distinguishes identical `Token.value` and can select an embedding table.
        """
        return (self.__fixed_args__ or {}).get("key", self.__key) or ""

    @property
    def value(self) -> str:
        """Token value used to index embeddings. Ideally descriptive, may be empty."""
        return (self.__fixed_args__ or {}).get("value", self.__value) or ""

    @property
    def features(self) -> AbstractSet[Feature]:
        """Token features. May be empty. Features can themselves have features."""
        return (self.__fixed_args__ or {}).get("features", self.__features) or set()

    @property
    def depth(self) -> int:
        """Maximum feature nesting depth. Ideally kept low."""
        if len(self.features) == 0:
            return 0

        return 1 + max(feature.token.depth for feature in self.features)

    def prune(self, depth: int, *, _current_depth: int = 0) -> Token:
        """Prune features to at most `depth` levels.

        `depth=0` removes all features.
        """
        if depth < 0:
            msg = f"Invalid {depth=}. Must be positive."
            raise ValueError(msg)

        if _current_depth < depth:
            for feature in self.features:
                feature.token.prune(depth=depth, _current_depth=_current_depth + 1)

        if _current_depth == depth:
            self.__features = None

        return self

    def add(self, features: Feature | Iterable[Feature], /) -> Self:
        """Add features to the token."""
        if isinstance(features, Feature):
            features = [features]

        if "features" in (self.__fixed_args__ or {}):
            msg = "Cannot add features to a token whose features are fixed."
            raise ValueError(msg)

        new_args = Token.Fixed()
        if "value" not in (self.__fixed_args__ or {}):
            new_args["value"] = self.value
        if "key" not in (self.__fixed_args__ or {}):
            new_args["key"] = self.key

        new_args["features"] = set(self.features).union(features)

        return self.__class__(**new_args)


class Feature(FingerpintMixin):
    """A feature is an abstract token with a feature name and a weight."""

    __slots__ = ("__name", "__token", "__weight")

    class Fixed(TypedDict, total=False):
        """Class-level defaults.

        `total=False` makes all fields optional. Types are non-optional to enforce
        correct values when provided.
        """

        name: str
        weight: float

    __fixed_args__: Fixed | None = None
    """Dictionary containing class-level fixed attribute values. May be empty.

    NOTE: the value is optional to save memory in the event no fixed values are set.
    """

    def __init__(
        self, token: Token, name: str | None = None, weight: float | None = None
    ) -> None:
        fixed = self.__fixed_args__ or self.Fixed()

        if name is not None and "name" in fixed:
            warnings.warn("Attempted to modify a fixed `name`.", stacklevel=2)

        if weight is not None and "weight" in fixed:
            warnings.warn("Attempted to modify a fixed `weight`.", stacklevel=2)

        self.__token = token
        self.__name = n if (n := fixed.get("name", name)) != "" else None
        self.__weight = w if (w := fixed.get("weight", weight)) != 1.0 else None

    @override
    def __init_subclass__(
        cls,
        *,
        name: str | None = None,
        weight: float | None = None,
        **kwargs: dict[str, object],
    ) -> None:
        """Optionally fix class-level values for `name` and `weight`.

        Trying to change a value already fixed by a superclass raises `ValueError`.
        """
        super().__init_subclass__(**kwargs)

        # Collect only the arguments that were explicitly provided
        provided = cls.Fixed()
        if name is not None:
            provided["name"] = name
        if weight is not None:
            provided["weight"] = weight

        if len(provided) == 0:
            return

        # Shallow-copy the superclass' fixed args to avoid accidental mutation
        cls.__fixed_args__ = cls.Fixed(**(cls.__fixed_args__ or {}))

        for arg_name in set(cls.__fixed_args__).intersection(provided):
            msg = f"`{arg_name}` was already fixed by the superclass."
            raise ValueError(msg)

        cls.__fixed_args__.update(provided)

    @property
    def token(self) -> Token:
        """The feature's 'value' represented by a token."""
        return self.__token

    @property
    def name(self) -> str:
        """Feature name. Defaults to `token.key`."""
        return self.__name if self.__name is not None else self.token.key

    @property
    def weight(self) -> float:
        """Non-negative weight. Defaults to 1.0."""
        return self.__weight if self.__weight is not None else 1.0
