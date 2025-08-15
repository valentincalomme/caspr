"""Tests related to pruning tokens."""

import pytest
from hypothesis import given
from hypothesis.strategies import integers

from caspr.token import PruningError, Token
from tests.strategies import tokens


@given(token=tokens(), depth=integers(min_value=0))
def test_prune_token(token: Token, depth: int) -> None:
    """Ensure that tokens get pruned to the correct depth."""
    pruned = token.prune(depth)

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


@given(token=tokens())
def test_token_depth(token: Token) -> None:
    """Checks that tokens never have negative depth."""
    assert token.depth >= 0


@given(token=tokens(), depth=integers(max_value=-1))
def test_prune_token_with_invalid_depth(token: Token, depth: int) -> None:
    """Ensure that passing a negative depth in pruning raises an error."""
    with pytest.raises(PruningError):
        token.prune(depth)
