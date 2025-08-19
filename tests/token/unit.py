"""General unit tests related to Token objects."""

from collections.abc import Set

from hypothesis import given
from hypothesis.strategies import just, none, text

from caspr.token import Feature, Token
from tests.strategies import features, keys, tokens, values


def test_simple_subclass() -> None:
    """Check that Token can be subclassed."""

    class Subclass(Token):
        """Simple subclass."""

    assert issubclass(Subclass, Token)


@given(key=keys() | none(), value=values() | none(), features=features() | none())
def test_default_instance_of_subclass_has_no_instance_fields(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Default instances of Token or Token subclasses should have no instance fields."""

    class Subclass(Token, key=key, value=value, features=features):
        """Token subclass with some frozen fields."""

    instance = Subclass()
    assert isinstance(instance, Subclass)
    assert len(instance.fields) == 0


@given(key=keys() | none(), value=values() | none(), features=features() | none())
def test_equality_with_subclasses(
    value: str | None, key: str | None, features: Set[Feature] | None
) -> None:
    """Equality is performed based on values, not based on the class of the object."""

    class Subclass(Token):
        """Simple subclass."""

    # Regardless of the exact subclass, tokens are equal if their values are equal
    token = Token(key=key, value=value, features=features)
    subclass = Subclass(key=key, value=value, features=features)

    assert token == subclass
    assert token is not subclass
    assert type(token) is not type(subclass)


@given(token=tokens())
def test_no_empty_fields_by_default(token: Token) -> None:
    """Test that no fields are frozen in an instance of the `Token` base class."""
    assert len(token.frozen_fields()) == 0


@given(token=tokens())
def test_non_negative_token_depth(token: Token) -> None:
    """Checks that tokens never have negative depth."""
    assert token.depth >= 0


@given(token=tokens())
def test_token_is_hashable(token: Token) -> None:
    """Checks that token instances are hashable."""
    hash(token)


@given(key=keys() | none(), value=values() | none(), features=features() | none())
def test_initialization(
    value: str | None, key: str | None, features: Set[Feature] | None
) -> None:
    """Ensure values aren't changed during initialization."""
    token = Token(value=value, key=key, features=features)

    assert token.value == (value if value is not None else "")
    assert token.key == (key if key is not None else "")
    assert token.features == (features if features is not None else set())


@given(
    key=text() | none() | just(""),
    value=text() | none() | just(""),
    features=features() | none() | just(set()),
)
def test_token_build_fields(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Checks that `Token.build_fields` returns the proper Fields instances."""
    fields = Token.build_fields(key=key, value=value, features=features)

    assert fields.get("value") == value
    assert fields.get("key") == key
    assert fields.get("features") == features


@given(token=tokens())
def test_equality_happens_by_value(token: Token) -> None:
    """Checks that different tokens are considered equal if their values are equal."""
    other = token.update()

    assert other is not token, "An updated token must be a new instance."
    assert other == token
    assert hash(other) == hash(token)

    assert token.value == other.value
    assert token.key == other.key
    assert token.features == other.features
