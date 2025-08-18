"""Tests related to creating subclasses from Token objects."""

from collections.abc import Set
from itertools import permutations
from types import new_class
from typing import Literal

import pytest
from hypothesis import given
from hypothesis.strategies import none, one_of, tuples

from caspr.token import Feature, Token
from tests.strategies import features, keys, values

FIELD_NAME = Literal["key", "value", "features"]


@given(key=keys() | none(), value=values() | none(), features=features() | none())
def test_frozen_subclass(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Create a subclass with frozen values and ensure that they are indeed frozen."""

    class FrozenTokenSubclass(Token, key=key, value=value, features=features):
        """Token subclass with frozen fields."""

    expected = Token.build_fields(key=key, value=value, features=features)

    assert FrozenTokenSubclass.frozen_fields() == expected


@pytest.mark.parametrize("order", permutations(Token.Fields.__annotations__.keys()))
@given(
    key=keys() | none(),
    value=values() | none(),
    features=features() | none(),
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


@given(
    args=one_of(*[
        tuples(keys(), none(), none()),
        tuples(none(), values(), none()),
        tuples(none(), none(), features()),
    ])
)
def test_invalid_subclass_usage_and_creation(
    args: tuple[str | None, str | None, Set[Feature] | None],
) -> None:
    """Checks that invalid subclass creation and initialization raise errors."""
    key, value, features = args

    class Subclass(Token, key=key, value=value, features=features):
        """Valid subclass with a frozen field."""

    with pytest.raises(ValueError, match="frozen"):
        Subclass(key=key, value=value, features=features)

    Subclass(key=None, value=None, features=None)

    with pytest.raises(ValueError, match="frozen"):

        class InvalidSubclass(Subclass, key=key, value=value, features=features):
            """Invalid subclassing of a subclass with a frozen field."""

    class ValidSubclass(Subclass, key=None, value=None, features=None):
        """Passing None is allowed."""
