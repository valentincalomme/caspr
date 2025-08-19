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
def test_create_subclass_with_any_number_of_frozen_fields(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Subclassing `Token` is always valid regardless of the number of frozen fields."""

    class Subclass(Token, key=key, value=value, features=features):
        """Token subclass with some frozen fields."""

    frozen = Subclass.frozen_fields()
    assert frozen.get("key") == key
    assert frozen.get("value") == value
    assert frozen.get("features") == features


@given(key=keys() | none(), value=values() | none(), features=features() | none())
def test_frozen_fields_are_shared_across_instances_and_subclasses(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Frozen fields should be shared across instances and subclasses."""
    # We filter out the single scenario where no field is frozen
    assume(any((key is not None, value is not None, features is not None)))

    # Subclassing Token with any or all frozen fields is always valid
    class Subclass(Token, key=key, value=value, features=features):
        """Token subclass with at least one frozen field."""

    # Ensure that frozen fields are indeed shared across instances of the subclass
    t1 = Subclass()
    t2 = Subclass()

    assert t1 is not t2
    assert t1 == t2
    assert all(getattr(t1, f) is getattr(t2, f) for f in Subclass.frozen_fields())

    # This should remain true even when we keep subclassing
    class OtherSubclass(Subclass):
        """Subclass that doesn't modify the frozen fields."""

    t1 = Subclass()
    t2 = OtherSubclass()

    assert t1 is not t2
    assert t1 == t2
    assert all(getattr(t1, f) is getattr(t2, f) for f in Subclass.frozen_fields())
    assert Subclass.frozen_fields() is OtherSubclass.frozen_fields()


@given(key=keys() | none(), value=values() | none(), features=features() | none())
def test_cannot_override_frozen_fields(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Frozen fields cannot be overridden  during initialization or subclassing."""
    # remove the one scenario where no field is frozen, which isn't interesting
    assume(any((key is not None, value is not None, features is not None)))

    class Subclass(Token, key=key, value=value, features=features):
        """Token subclass with at least one frozen field."""

    with pytest.raises(ValueError, match="frozen"):
        Subclass(key=key, value=value, features=features)

    Subclass()

    with pytest.raises(ValueError, match="frozen"):

        class InvalidSubclass(Subclass, key=key, value=value, features=features):
            """Invalid subclassing of a subclass with already frozen fields."""

    class ValidSubclass(Subclass):
        """We can always subclass a Token class, even if it has frozen fields."""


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
