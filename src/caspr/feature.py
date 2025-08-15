from __future__ import annotations

from typing import TYPE_CHECKING, Final, ReadOnly, Self, TypedDict, Unpack, override

if TYPE_CHECKING:
    from caspr.token import Token


class Feature:
    """A feature is an abstract token with a feature name and a weight."""

    class Fields(TypedDict, total=False):
        """Feature fields."""

        name: ReadOnly[str]
        token: ReadOnly[Token]
        weight: ReadOnly[float]

    __slots__ = ("__fields",)

    __fields: Final[Fields]
    """Instance variable holding the feature's fields"""

    __frozen: Fields = Fields()
    """Fields whose value is set at the class level."""

    @classmethod
    def frozen_fields(cls) -> Fields:
        """Fields frozen at the class level."""
        return cls.__frozen

    def __init__(
        self,
        token: Token | None = None,
        *,
        name: str | None = None,
        weight: float | None = None,
    ) -> None:
        self.__fields = Feature.build_fields(token=token, name=name, weight=weight)

        if clashes := set(self.fields).intersection(self.__frozen):
            msg = f"Attempted to override frozen fields: {', '.join(sorted(clashes))}."
            raise ValueError(msg)

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}"
            f"[name='{self.name}', "
            f"{self.token}, "
            f"weight='{self.weight}']"
        )

    @override
    @classmethod
    def __init_subclass__(
        cls,
        *,
        token: Token | None = None,
        name: str | None = None,
        weight: float | None = None,
        **kwargs: object,
    ) -> None:
        """Allows setting class-level attributes using class arguments.

        NOTE: As a rule-of-thumb, subclasses may only restrict class-level settings.
        """
        super().__init_subclass__(**kwargs)

        frozen = Feature.build_fields(token=token, name=name, weight=weight)
        inherited = cls.__frozen.copy()

        if clashes := set(frozen).intersection(inherited):
            msg = f"Attempted to freeze already frozen fields: {', '.join(clashes)}"
            raise ValueError(msg)

        cls.__frozen = {**inherited, **frozen}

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

    @property
    def fields(self) -> Fields:
        """The feature's fields."""
        return self.__fields

    @property
    def name(self) -> str:
        """Feature name. Defaults to `token.key`."""
        return self.__frozen.get("name", self.fields.get("name", self.token.key))

    @property
    def token(self) -> Token:
        """The feature's 'value' represented by a token."""
        if (token := self.__frozen.get("token", self.fields.get("token"))) is None:
            msg = "No `token` found in `self.fields` or `self.frozen`."
            raise AttributeError(msg)
        return token

    @property
    def weight(self) -> float:
        """Non-negative weight. Defaults to 1.0."""
        return self.__frozen.get("weight", self.fields.get("weight", 1.0))

    def update(self, **fields: Unpack[Fields]) -> Self:
        """Update the fields of the token."""
        return type(self)(
            name=fields.get("name", self.fields.get("name")),
            token=fields.get("token", self.fields.get("token")),
            weight=fields.get("weight", self.fields.get("weight")),
        )

    @staticmethod
    def build_fields(
        *,
        name: str | None = None,
        token: Token | None = None,
        weight: float | None = None,
    ) -> Fields:
        """Build a Fields dictionary by filtering the null values."""
        name_fields = (
            Feature.Fields(name=name) if name is not None else Feature.Fields()
        )
        token_fields = (
            Feature.Fields(token=token) if token is not None else Feature.Fields()
        )
        weight_fields = (
            Feature.Fields(weight=weight) if weight is not None else Feature.Fields()
        )
        return {**name_fields, **token_fields, **weight_fields}
