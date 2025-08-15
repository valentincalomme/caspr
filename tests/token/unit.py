"""General unit tests related to Token objects."""

from collections.abc import Set

from hypothesis import given
from hypothesis.strategies import none, text

from caspr.feature import Feature
from caspr.token import Token
from tests.strategies import features, tokens


@given(value=text() | none(), key=text() | none(), features=features() | none())
def test_initialization(
    value: str | None, key: str | None, features: Set[Feature] | None
) -> None:
    """Ensure values aren't changed during initialization."""
    token = Token(value=value, key=key, features=features)

    assert token.value == (value if value is not None else "")
    assert token.key == (key if key is not None else "")
    assert token.features == (features if features is not None else set())


@given(key=text() | none(), value=text() | none(), features=features() | none())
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
