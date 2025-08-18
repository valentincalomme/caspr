"""Tests related to pruning tokens."""

from types import FunctionType

import pytest
from hypothesis import given
from hypothesis.strategies import integers

from caspr.token import Token
from tests.utils.strategies.token import tokens


@pytest.mark.parametrize("method", [Token.update, Token.augment, Token.prune])
def test_mutations_return_new_instance_of_self(method: FunctionType) -> None:
    """Ensure that mutation methods return a new instance of the same subclas."""

    class Subclass(Token):
        """Some subclass."""

    token = Subclass()
    updated_token = getattr(token, method.__name__)()

    assert type(token) is Subclass
    assert type(updated_token) is Subclass
    assert token is not updated_token
    assert token == updated_token


@given(token=tokens(), depth=integers())
def test_prune_token(token: Token, depth: int) -> None:
    """Ensure that tokens get pruned to the correct depth."""
    pruned = token.prune(depth)
    depth = max(0, depth)

    assert token is not pruned
    """A pruned token must be a new instance, even if the content hasn't changed."""

    assert pruned.depth >= 0
    """A token's depth must always be positive, even after pruning."""

    assert pruned.depth <= depth
    """The pruned token's depth must always be within the desired depth."""

    if depth < token.depth:
        """If the desired depth is lower than the token's ..."""

        assert pruned.depth == depth
        """ .. it must be pruned exactly to the desired depth."""

        assert pruned != token
        """ .. its content must be different than before."""

    if token.depth <= depth:
        """If the token is already within the desired depth ..."""
        assert pruned == token
        """ .. its content must remain the same, even if it's a new instance."""
