"""Tests related to creating subclasses from Token objects."""

import itertools
from collections.abc import Set
from types import new_class
from typing import Literal

import pytest
from hypothesis import given
from hypothesis.strategies import none, text

from caspr.feature import Feature
from caspr.token import Token
from tests.strategies import features, tokens

FIELD_NAME = Literal["key", "value", "features"]


def test_no_frozen_fields_by_default() -> None:
    """Test that no fields are frozen by default."""
    assert Token.frozen_fields() == Token.Fields()


@given(token=tokens())
def test_no_frozen_fields_in_base_class(token: Token) -> None:
    """Test that no fields are frozen in a `Token` instance."""
    assert token.frozen_fields() == Token.Fields()


@given(key=text() | none(), value=text() | none(), features=features() | none())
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


@pytest.mark.parametrize("order", itertools.permutations(["key", "value", "features"]))
@given(key=text() | none(), value=text() | none(), features=features() | none())
def test_frozen_subclass_multi_inheritance(
    order: tuple[FIELD_NAME, FIELD_NAME, FIELD_NAME],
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
