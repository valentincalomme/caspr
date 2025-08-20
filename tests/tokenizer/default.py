"""Tests related to the default tokenizer."""

from hypothesis import given
from hypothesis.strategies import builds, characters, text

from caspr.tokenizer import RandomTokenizer, Tokenizer, WindowTokenizer, WordTokenizer
from tests.strategies.tokenizer import random_tokenizers, window_tokenizers


@given(
    tokenizer=builds(Tokenizer)
    | builds(WordTokenizer)
    | window_tokenizers()
    | random_tokenizers(),
    text=text(characters()),
)
def test_lossless_tokenization(tokenizer: Tokenizer, text: str) -> None:
    """Ensure that tokenization is lossless."""
    tokens = list(tokenizer(text, safe=True))

    assert all(len(token.value) > 0 for token in tokens)
    assert "".join(token.value for token in tokenizer(text)) == text


@given(text=text(characters(), min_size=1))
def test_default_tokenizer(text: str) -> None:
    """Ensures the default tokenizer returns individual characters."""
    for token in Tokenizer()(text):
        assert len(token.value) == 1


@given(text=text(characters(), min_size=1))
def test_word_tokenizer(text: str) -> None:
    """Ensures that tokens don't contain whitespaces or are individual whitespaces."""
    for token in WordTokenizer()(text):
        if token.value.isspace():
            assert len(token.value) == 1
        else:
            assert all(not char.isspace() for char in token.value)


@given(text=text(characters(), min_size=1), tokenizer=random_tokenizers())
def test_random_tokenizer(text: str, tokenizer: RandomTokenizer) -> None:
    """Checks the tokenizer's determinism and that tokens are the right size."""
    tokens = list(tokenizer(text))
    for token in tokens:
        assert (
            min(len(text), tokenizer.min_length)
            <= len(token.value)
            <= tokenizer.max_length
        )

    tokenizer.reset()

    assert tokens == list(tokenizer(text))


@given(text=text(characters(), min_size=1), tokenizer=window_tokenizers())
def test_window_tokenizer(text: str, tokenizer: WindowTokenizer) -> None:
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
