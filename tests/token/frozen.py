"""Tests related to creating subclasses from Token objects."""

from collections.abc import Set
from itertools import permutations
from types import new_class

import pytest
from hypothesis import assume, given
from hypothesis.strategies import none, sampled_from

from caspr.token import Feature, Token
from tests.strategies import features, keys, values


@given(key=keys() | none(), value=values() | none(), features=features() | none())
def test_frozen_subclass(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Create a subclass with frozen values and ensure that they are indeed frozen."""
    assume(any((key is not None, value is not None, features is not None)))

    class Subclass(Token, key=key, value=value, features=features):
        """Token subclass with some frozen fields."""

    frozen = Subclass.frozen_fields()

    assert frozen.get("key") == key
    assert frozen.get("value") == value
    assert frozen.get("features") == features

    with pytest.raises(ValueError, match="frozen"):
        Subclass(key=key, value=value, features=features)

    instance = Subclass(key=None, value=None, features=None)
    assert len(instance.fields) == 0
    assert instance.frozen_fields() == frozen

    with pytest.raises(ValueError, match="frozen"):

        class InvalidSubclass(Subclass, key=key, value=value, features=features):
            """Invalid subclassing of a subclass with already frozen fields."""

    class ValidSubclass(Subclass, key=None, value=None, features=None):
        """Passing None is allowed."""

    assert ValidSubclass.frozen_fields() == Subclass.frozen_fields()


@given(
    fields=sampled_from(list(permutations(["key", "value", "features"]))),
    key=keys(),
    value=values(),
    features=features(),
)
def test_frozen_subclass_multiple_inheritance(
    fields: tuple[str, str, str], key: str, value: str, features: Set[Feature]
) -> None:
    """Create multiple subclasses and validates the frozen fields at each level."""
    base_type: type[Token] = Token

    frozen = Token.Fields(key=key, value=value, features=features)
    idx = 0

    for idx, n in enumerate(fields):
        base_type = new_class(f"T{idx}", bases=(base_type,), kwds={n: frozen.get(n)})

        expected = {field: frozen.get(field) for field in fields[: idx + 1]}

        assert dict(base_type.frozen_fields()) == expected
        assert len(base_type.frozen_fields()) == idx + 1

        frozen_instance = base_type()

        assert len(frozen_instance.fields) == 0
        assert dict(frozen_instance.frozen_fields()) == expected
