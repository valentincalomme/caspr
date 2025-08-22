import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.token import Token
from caspr.vocabulary import Vocabulary
from tests.strategies.token import tokens


@given(st.integers(min_value=1) | st.none())
def test_constructor_without_data(max_size: int) -> None:
    """Test default constuctor."""
    vocabulary = Vocabulary[str](max_size=max_size)
    assert len(vocabulary.data) == 0


@given(st.lists(tokens(max_depth=1), min_size=1))
def test_constructor_with_data_and_idempotence(tokens: list[Token]) -> None:
    """Test default constuctor and check for idempotence."""
    n_tokens = len(set(tokens))
    vocabulary = Vocabulary[Token](tokens)

    assert len(vocabulary.data) == n_tokens
    vocabulary.add(tokens)

    assert len(vocabulary.data) == n_tokens

    assert max(vocabulary.data.values()) == n_tokens - 1
    assert min(vocabulary.data.values()) == 0


@given(tokens(max_depth=1))
def test_adding_existing_tokens_silently_exits(token: Token) -> None:
    """Test default constuctor and check for idempotence."""
    vocabulary = Vocabulary[Token]([token] * 10)

    assert len(vocabulary.data) == 1
    vocabulary.add([token] * 10)
    assert len(vocabulary.data) == 1

    assert max(vocabulary.data.values()) == 0
    assert min(vocabulary.data.values()) == 0


def test_invalid_initialization_negative_max_size() -> None:
    """Check that invalid values are raised."""
    with pytest.raises(ValueError, match="must be strictly positive"):
        Vocabulary(max_size=-1)

    with pytest.raises(ValueError, match="must be strictly positive"):
        Vocabulary(max_size=0)
