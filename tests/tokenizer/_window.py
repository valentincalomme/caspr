import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from caspr.tokenizer import WindowTokenizer
from tests.strategies.tokenizer import window_tokenizers


@example(tokenizer=WindowTokenizer(window_size=2, offset=1), text="Hello world!")
@given(tokenizer=window_tokenizers(), text=st.text(st.characters(), min_size=1))
def test_window_tokenizer(tokenizer: WindowTokenizer, text: str) -> None:
    """Checks that the returned tokens are the right size."""
    tokens = list(tokenizer(text))

    first = tokens[0]

    assert len(tokens) > 0

    if len(tokens) == 1 or len(text) < tokenizer.offset:
        assert len(first.value) == len(text)
        return

    assert all(len(token.value) == tokenizer.window_size for token in tokens[1:-1])

    last = tokens[-1]

    assert len(first.value) == (
        tokenizer.offset if tokenizer.offset > 0 else tokenizer.window_size
    )

    remainder = (len(text) - tokenizer.offset) % tokenizer.window_size
    assert len(last.value) == (tokenizer.window_size if remainder == 0 else remainder)


def test_invalid_initialization_window_tokenizer() -> None:
    """Ensures an error is raised if a negative offset is provided."""
    with pytest.raises(ValueError, match="window size"):
        WindowTokenizer(window_size=-1, offset=-2)

    with pytest.raises(ValueError, match="window size"):
        WindowTokenizer(window_size=-1)

    with pytest.raises(ValueError, match="offset"):
        WindowTokenizer(window_size=1, offset=2)
