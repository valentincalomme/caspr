"""Tests related to creating subclasses from Token objects."""

from collections.abc import Set
from itertools import permutations
from types import new_class
from typing import Literal

import pytest
from hypothesis import given
from hypothesis.strategies import just, none, text

from caspr.token import Feature, Token
from tests.strategies import features

FIELD_NAME = Literal["key", "value", "features"]


@given(
    key=text() | none() | just(""),
    value=text() | none() | just(""),
    features=features() | none() | just(set()),
)
def test_frozen_subclass(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Create a subclass with frozen values and ensure that they are indeed frozen."""

    class FrozenTokenSubclass(Token, key=key, value=value, features=features):
        """Token subclass with frozen fields."""

    expected = Token.build_fields(key=key, value=value, features=features)

    assert FrozenTokenSubclass.frozen_fields() == expected

    frozen_instance = FrozenTokenSubclass()

    assert all(
        getattr(frozen_instance, name) == field for name, field in expected.items()
    )


@pytest.mark.parametrize("order", permutations(Token.Fields.__annotations__.keys()))
@given(
    key=text() | none() | just(""),
    value=text() | none() | just(""),
    features=features() | none() | just(set()),
)
def test_frozen_subclass_multi_inheritance(
    order: tuple[str, ...],
    key: str | None,
    value: str | None,
    features: Set[Feature] | None,
) -> None:
    """Create multiple subclasses and validates the frozen fields at each level."""
    base_type: type[Token] = Token

    frozen = Token.build_fields(key=key, value=value, features=features)
    idx = 0

    for idx, field_name in enumerate(order):
        base_type = new_class(
            f"SubclassLevel_{idx}",
            bases=(base_type,),
            kwds={field_name: frozen.get(field_name)},
        )

        expected = {
            name: frozen_value
            for name in order[: idx + 1]
            if (frozen_value := frozen.get(name)) is not None
        }
        assert dict(base_type.frozen_fields()) == expected

        frozen_instance = base_type()

        assert all(
            getattr(frozen_instance, name) == field for name, field in expected.items()
        )


@given(key=text() | just(""))
def test_cannot_assign_to_frozen_key(key: str) -> None:
    """Checks that passing any value for a frozen field (key) raises an error."""

    class Subclass(Token, key=key):
        """Subclass with a frozen key."""

    with pytest.raises(ValueError, match="frozen"):
        Subclass(key=key)

    Subclass(key=None)


@given(value=text() | just(""))
def test_cannot_assign_to_frozen_value(value: str) -> None:
    """Checks that passing any value for a frozen field (value) raises an error."""

    class Subclass(Token, value=value):
        """Subclass with a frozen value."""

    with pytest.raises(ValueError, match="frozen"):
        Subclass(value=value)
    Subclass(value=None)


@given(features=features() | just(set()))
def test_cannot_assign_to_frozen_features(features: Set[Feature]) -> None:
    """Checks that passing any value for a frozen field (features) raises an error."""

    class Subclass(Token, features=features):
        """Subclass with a frozen features."""

    with pytest.raises(ValueError, match="frozen"):
        Subclass(features=features)

    Subclass(features=None)


@given(key=text() | just(""))
def test_cannot_override_frozen_key(key: str) -> None:
    """Check that you cannot override an already frozen field (key)."""

    class Subclass(Token, key=key):
        """First subclass."""

    with pytest.raises(ValueError, match="frozen"):

        class InvalidSubclass(Subclass, key=key):
            """Invalid subclassing of a subclass with a frozen field."""

    class ValidSubclass(Subclass, key=None):
        """Passing None is allowed."""


@given(value=text() | just(""))
def test_cannot_override_frozen_value(value: str) -> None:
    """Check that you cannot override an already frozen field (value)."""

    class Subclass(Token, value=value):
        """First subclass."""

    with pytest.raises(ValueError, match="frozen"):

        class InvalidSubclass(Subclass, value=value):
            """Invalid subclassing of a subclass with a frozen field."""

    class ValidSubclass(Subclass, value=None):
        """Passing None is allowed."""


@given(features=features() | just(set()))
def test_cannot_override_frozen_features(features: Set[Feature]) -> None:
    """Check that you cannot override an already frozen field (features)."""

    class Subclass(Token, features=features):
        """First subclass."""

    with pytest.raises(ValueError, match="frozen"):

        class InvalidSubclass(Subclass, features=features):
            """Invalid subclassing of a subclass with a frozen field."""

    class ValidSubclass(Subclass, features=None):
        """Passing None is allowed."""
