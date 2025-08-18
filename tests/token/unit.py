"""General unit tests related to Token objects."""

from collections.abc import Set

from hypothesis import example, given
from hypothesis.strategies import none, text

from caspr.token import Feature, Token
from tests.strategies import features, tokens


@given(token=tokens())
@example(token=Token())
def test_no_empty_fields_by_default(token: Token) -> None:
    """Test that no fields are frozen in an instance of the `Token` base class."""
    assert len(token.frozen_fields()) == 0


@given(token=tokens())
@example(token=Token())
def test_non_negative_token_depth(token: Token) -> None:
    """Checks that tokens never have negative depth."""
    assert token.depth >= 0


@given(token=tokens())
@example(token=Token())
def test_token_is_hashable(token: Token) -> None:
    """Checks that token instances are hashable."""
    hash(token)


@given(value=text() | none(), key=text() | none(), features=features() | none())
@example(value=None, key=None, features=None)
@example(value="", key="", features=set())
@example(value="", key="", features=frozenset())
def test_initialization(
    value: str | None, key: str | None, features: Set[Feature] | None
) -> None:
    """Ensure values aren't changed during initialization."""
    token = Token(value=value, key=key, features=features)

    assert token.value == (value if value is not None else "")
    assert token.key == (key if key is not None else "")
    assert token.features == (features if features is not None else set())


@given(key=text() | none(), value=text() | none(), features=features() | none())
@example(value=None, key=None, features=None)
@example(value="", key="", features=set())
@example(value="", key="", features=frozenset())
def test_token_build_fields(
    key: str | None, value: str | None, features: Set[Feature] | None
) -> None:
    """Checks that `Token.build_fields` returns the proper Fields instances."""
    fields = Token.build_fields(key=key, value=value, features=features)

    assert fields.get("value") == value
    assert fields.get("key") == key
    assert fields.get("features") == features


@given(token=tokens())
@example(token=Token())
def test_equality_happens_by_value(token: Token) -> None:
    """Checks that different tokens are considered equal if their values are equal."""
    other = token.update()

    assert other is not token, "An updated token must be a new instance."
    assert other == token
    assert hash(other) == hash(token)

    assert token.value == other.value
    assert token.key == other.key
    assert token.features == other.features
