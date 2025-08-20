"""Tests related to the default tokenizer."""

import importlib
import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.tokenizer import RandomTokenizer, Tokenizer, WindowTokenizer, WordTokenizer
from tests.strategies.tokenizer import random_tokenizers, tokenizers, window_tokenizers


@given(tokenizer=tokenizers(include_pre_trained=True), text=st.text(st.characters()))
def test_lossless_tokenization(tokenizer: Tokenizer, text: str) -> None:
    """Ensure that tokenization is lossless."""
    tokens = list(tokenizer(text, safe=True))

    assert all(len(token.value) > 0 for token in tokens)
    assert "".join(token.value for token in tokenizer(text)) == text
    assert repr(tokenizer)


@given(tokenizer=st.just(Tokenizer()), text=st.text(st.characters(), min_size=1))
def test_default_tokenizer(tokenizer: Tokenizer, text: str) -> None:
    """Ensures the default tokenizer returns individual characters."""
    for token in tokenizer(text):
        assert len(token.value) == 1


@given(tokenizer=st.just(WordTokenizer()), text=st.text(st.characters(), min_size=1))
def test_word_tokenizer(tokenizer: WordTokenizer, text: str) -> None:
    """Ensures that tokens don't contain whitespaces or are individual whitespaces."""
    for token in tokenizer(text):
        if token.value.isspace():
            assert len(token.value) == 1
        else:
            assert all(not char.isspace() for char in token.value)


@given(tokenizer=random_tokenizers(), text=st.text(st.characters(), min_size=1))
def test_random_tokenizer(tokenizer: RandomTokenizer, text: str) -> None:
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


def test_invalid_initialization_random_tokenizer() -> None:
    """Ensures an error is raised if a random tokenizer is not initialized correctly."""
    with pytest.raises(ValueError, match="Invalid lengths"):
        RandomTokenizer(min_length=-1, max_length=1)

    with pytest.raises(ValueError, match="Invalid lengths"):
        RandomTokenizer(max_length=0)

    with pytest.raises(ValueError, match="Invalid lengths"):
        RandomTokenizer(min_length=-2, max_length=-1)


def test_caching_with_pre_trained_tokenizers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure that caching works with pre-trained tokenizers."""
    with tempfile.TemporaryDirectory() as temp_dir:
        mod = importlib.import_module("caspr.tokenizer._pre_trained")

        mod.PreTrainedTokenizer.cache_folder = Path(temp_dir)

        def mock_from_pretrained(_: str) -> object:
            return mod.HFTokenizer.from_file("tests/assets/minimal-tokenizer.json")

        monkeypatch.setattr(
            mod.HFTokenizer, "from_pretrained", staticmethod(mock_from_pretrained)
        )

        # Mock loading the tokenizer from the internet
        mod.PreTrainedTokenizer("bert-base-uncased", cached=True)
        # Now that the model is available in the temp dir, load it again from file
        mod.PreTrainedTokenizer("bert-base-uncased", cached=True)
        # Try downloading it again, without using the cache
        mod.PreTrainedTokenizer("bert-base-uncased", cached=False)
