import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.tokenizer import RandomTokenizer
from tests.strategies.tokenizer import random_tokenizers


@given(tokenizer=random_tokenizers(), text=st.text(st.characters(), min_size=1))
def test_random_tokenizer(tokenizer: RandomTokenizer, text: str) -> None:
    """Checks the tokenizer's determinism and that tokens are the right size."""
    tokens = list(tokenizer(text))
    offset = 0
    for token in tokens:
        assert (
            min(len(text) - offset, tokenizer.min_length)
            <= len(token.value)
            <= tokenizer.max_length
        )
        offset += len(token.value)

    tokenizer.reset()

    assert tokens == list(tokenizer(text))


@given(
    lengths=st.tuples(st.integers(), st.integers()).filter(
        lambda x: x[0] <= 0 and x[1] >= x[0]
    )
    | st.tuples(st.integers(), st.integers()).filter(lambda x: x[1] < x[0])
    | st.tuples(st.integers(), st.integers()).filter(
        lambda x: x[0] <= x[1] and x[1] < 1
    )
)
def test_invalid_initialization_random_tokenizer(lengths: tuple[int, int]) -> None:
    """Ensures an error is raised if a random tokenizer is not initialized correctly."""
    min_length, max_length = lengths
    with pytest.raises(ValueError, match="Invalid lengths"):
        RandomTokenizer(min_length=min_length, max_length=max_length)
