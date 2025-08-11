"""Mixins used throughout CASPr to prevent code duplication."""

from collections.abc import Collection, Hashable, Iterable, Mapping, Sequence
from typing import final, override


class FingerpintMixin:
    """Generates a fingerprint for the object to assert equality and define a hash."""

    __fingerprint_attributes__: Iterable[str]
    """Attributes use to define the fingerprint."""

    @final
    @override
    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, type(self)):
            return False
        return self.__fingerprint == other.__fingerprint

    @final
    @override
    def __hash__(self) -> int:
        return hash(self.__fingerprint)

    @final
    @property
    def __fingerprint(self) -> Hashable:
        """Defines the fingerprint of the object."""
        if unknowns := {
            f for f in self.__fingerprint_attributes__ if not hasattr(self, f)
        }:
            msg = f"{self} misses the following fingerprint attributes: {unknowns}"
            raise AttributeError(msg)

        return tuple(
            self.__make_hashable(getattr(self, f))
            for f in set(self.__fingerprint_attributes__)
        )

    def __make_hashable(self, value: object) -> Hashable:
        """Ensure mutable objects are hashed based on their content."""
        if isinstance(value, str):
            return hash(value)

        if isinstance(value, Collection):
            if isinstance(value, Mapping):
                return frozenset(
                    (self.__make_hashable(k), self.__make_hashable(v))
                    for k, v in value.items()
                )
            return frozenset(self.__make_hashable(v) for v in value)

        if isinstance(value, (Sequence, Iterable)):
            return tuple(self.__make_hashable(v) for v in value)

        return hash(value)

    @override
    @classmethod
    def __init_subclass__(cls, **kwargs: dict[str, object]) -> None:
        """Sets __fingerprint__ to __slots__ if not explicitly provided."""
        if not hasattr(cls, "__fingerprint_attributes__"):
            if "__slots__" not in cls.__dict__:
                msg = f"{cls} must define __slots__."
                raise TypeError(msg)
            cls.__fingerprint_attributes__ = cls.__dict__["__slots__"]

        cls.__fingerprint_attributes__ = tuple(
            f if not f.startswith("__") else f"_{cls.__name__}{f}"
            for f in cls.__fingerprint_attributes__
        )

        if len(cls.__fingerprint_attributes__) == 0:
            msg = "__fingerprint_attributes__ must not be empty."
            raise ValueError(msg)

        super().__init_subclass__(**kwargs)
