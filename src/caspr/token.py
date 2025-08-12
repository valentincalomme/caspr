from __future__ import annotations

from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Literal, Self, TypedDict, override

from caspr.utils.mixins.fingerprint import FingerpintMixin

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Set as AbstractSet


class Token(FingerpintMixin):
    """A token can represent inputs, targets, tasks, or even a feature's value."""

    __slots__ = ("__features", "__key", "__value")

    class Signature(TypedDict, total=False):
        """Dictionary containing class-level fixed attribute values. May be empty.

        NOTE: the value is optional to save memory in the event no fixed values are set.
        """

        value: str
        key: str
        features: AbstractSet[Feature]

    class Config(TypedDict, total=False):
        """Token configuration."""

        fixed: Token.Signature
        """Arguments that are fixed at the class-level."""

        max_depth: int | None
        """Maximum feature depth allowed for the token."""

        depth_mode: Literal["strict", "prune"]
        """How to deal with tokens exceeding their defined max depth.

        - `strict`: raise an error
        - `prune`: prune the token to the maximum depth but do not raise an error
        """

        mutable_features: bool
        """Whether fixed features are allowed to be extended."""

    __config__ = Config()

    def __init__(
        self,
        value: str,
        *,
        key: str | None = None,
        features: AbstractSet[Feature] | None = None,
    ) -> None:
        """Create a token.

        `value` is required. `key` and `features` are optional. Falsy values are stored
        as `None` to save memory. If a value is fixed, the instance will store it as
        `None` and use the class value instead.
        """
        self.__validate_init_args(value=value, key=key, features=features)

        fixed = self.__config__.get("fixed", {})

        self.__value = None if "value" in fixed or value == "" else value
        self.__key = None if "key" in fixed or key == "" else key
        self.__features = None if "features" in fixed or features == set() else features

        self.__validate_depth()

    @override
    def __init_subclass__(
        cls,
        *,
        config: Config | None = None,
        **kwargs: dict[str, object],
    ) -> None:
        """Optionally fix class-level values for `key` and `features`.

        Trying to change a value already fixed by a superclass raises `ValueError`.
        """
        super().__init_subclass__(**kwargs)

        if config is None:  # no need to do anything else
            return

        # Start from inherited fixed args without mutating the parent
        base = cls.__config__.copy()

        # Detect any clashes with previously fixed keys
        if clashes := set(base.get("fixed", {})).intersection(config.get("fixed", {})):
            msg = f"{', '.join(sorted(clashes))} already fixed by a superclass."
            raise ValueError(msg)

        base.update(config)
        cls.__config__ = base

    @property
    def key(self) -> str:
        """Token key.

        Distinguishes identical `Token.value` and can select an embedding table.
        """
        return self.__config__.get("fixed", {}).get("key", self.__key or "")

    @property
    def value(self) -> str:
        """Token value used to index embeddings. Ideally descriptive, may be empty."""
        return self.__config__.get("fixed", {}).get("value", self.__value or "")

    @property
    def features(self) -> AbstractSet[Feature]:
        """Token features. May be empty. Features can themselves have features."""
        return self.__config__.get("fixed", {}).get(
            "features", self.__features or set()
        )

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

        if not self.__config__.get(
            "mutable_features", False
        ) and "features" in self.__config__.get("fixed", {}):
            msg = "Cannot add features to a token whose features are fixed."
            raise ValueError(msg)

        signature = Token.Signature(features=set(self.features).union(features))

        if "value" not in self.__config__.get("fixed", {}):
            signature["value"] = self.value
        if "key" not in self.__config__.get("fixed", {}):
            signature["key"] = self.key

        return self.__class__(**signature)

    def __validate_init_args(
        self, value: str, key: str | None, features: AbstractSet[Feature] | None = None
    ) -> None:
        # Collect only the arguments that were explicitly provided
        provided = Token.Signature(value=value)
        if key is not None:
            provided["key"] = key
        if features is not None:
            provided["features"] = features

        clashes = set(self.__config__.get("fixed", {})).intersection(provided)
        # Remove features from clashes if we allow mutable features
        if self.__config__.get("mutable_features", False):
            clashes.remove("features")

        # Detect any collisions with previously fixed keys
        if clashes:
            msg = f"Attempted to set fixed arguments: {', '.join(sorted(clashes))}."
            raise ValueError(msg)

    def __validate_depth(self) -> None:
        """Validates whether the token has valid depth."""
        if (max_depth := self.__config__.get("max_depth")) is None:
            return

        if self.depth > max_depth:
            match self.__config__.get("depth_mode", "strict"):
                case "strict":
                    msg = f"Token exceeds allowed feature depth: {self.depth}"
                    raise ValueError(msg)
                case "prune":
                    self.prune(depth=max_depth)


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

    __fixed__ = Fixed()
    """Dictionary containing class-level fixed attribute values. May be empty.

    NOTE: the value is optional to save memory in the event no fixed values are set.
    """

    def __init__(
        self, token: Token, *, name: str | None = None, weight: float | None = None
    ) -> None:
        self.__token = token

        clashes = set()
        if name is not None and "name" in self.__fixed__:
            clashes.add("name")
        if name is not None and "weight" in self.__fixed__:
            clashes.add("weight")

        if clashes:
            msg = f"{', '.join(sorted(clashes))} already fixed by a superclass."
            raise ValueError(msg)

        self.__name = None if "name" in self.__fixed__ or name == "" else name
        self.__weight = None if "weight" in self.__fixed__ or weight == 1.0 else weight

    @override
    def __init_subclass__(
        cls,
        *,
        fixed: Fixed | None = None,
        **kwargs: dict[str, object],
    ) -> None:
        """Optionally fix class-level values for `name` and `weight`.

        Trying to change a value already fixed by a superclass raises `ValueError`.
        """
        super().__init_subclass__(**kwargs)

        if fixed is None:
            return

        # Start from inherited fixed args without mutating the parent
        base = cls.__fixed__.copy()

        # Detect any clashes with previously fixed keys
        if clashes := set(base).intersection(fixed):
            msg = f"{', '.join(sorted(clashes))} already fixed by a superclass."
            raise ValueError(msg)

        base.update(fixed)
        cls.__fixed__ = base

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
