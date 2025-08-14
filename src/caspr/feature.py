from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast, override

if TYPE_CHECKING:
    from caspr.token import Token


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
        self.fields = cast(
            "Feature.Fields",
            {
                k: v
                for k, v in {"name": name, "token": token, "weight": weight}.items()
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
        if (token := self.frozen.get("token", self.fields.get("token"))) is None:
            msg = "No `token` found in `self.fields` or `self.frozen`."
            raise AttributeError(msg)
        return token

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
