"""Tests dealing with equality checks of tokens."""

from hypothesis import given

from caspr.token import Token
from tests.strategies import tokens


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
