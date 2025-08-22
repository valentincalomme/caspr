"""Tests related to the default tokenizer."""

import importlib
import itertools
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import override

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from caspr.token import Token
from caspr.tokenizer import (
    PatternTokenizer,
    PreTrainedTokenizer,
    RandomTokenizer,
    Tokenizer,
    WindowTokenizer,
    WordTokenizer,
)
from tests.strategies.tokenizer import random_tokenizers, tokenizers, window_tokenizers


@settings(suppress_health_check=[HealthCheck.too_slow])
@example(
    tokenizer=PreTrainedTokenizer(
        path="Noctiro/Randeng-T5-784M-MultiTask-Chinese-with-tokenizer-json"
    ),
    text="\x98\x1eè",
).via("Ensures test coverage by triggering specific handling in the code.")
@given(
    tokenizer=tokenizers(include_pre_trained=True),
    text=st.text(st.characters(blacklist_categories=["Cs"])),
)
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
    for token, next_token in itertools.pairwise(tokenizer(text)):
        # an alphanumeric token may not be followed by another alphanumeric token
        assert not (token.value.isalnum() and next_token.value.isalnum())

        if token.value.isspace():
            assert len(token.value) == 1
        else:
            assert all(not char.isspace() for char in token.value)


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


def test_invalid_initialization_random_tokenizer() -> None:
    """Ensures an error is raised if a random tokenizer is not initialized correctly."""
    with pytest.raises(ValueError, match="Invalid lengths"):
        RandomTokenizer(min_length=-1, max_length=1)

    with pytest.raises(ValueError, match="Invalid lengths"):
        RandomTokenizer(max_length=0)

    with pytest.raises(ValueError, match="Invalid lengths"):
        RandomTokenizer(min_length=-2, max_length=-1)


def test_pattern_tokenizer_pattern() -> None:
    """Test whether the pattern is changed when set to safe mode."""
    unsafe = PatternTokenizer(r"\d+", safe=False)
    safe = PatternTokenizer(r"\d+", safe=True)
    assert unsafe.pattern != safe.pattern
    assert repr(safe) != repr(unsafe)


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


@pytest.mark.parametrize(
    "size",
    [pytest.param(-1, id="negative size"), pytest.param(0, id="empty chunk")],
)
@given(text=st.text(st.characters(), min_size=2))
def test_safe_tokenization_raises_on_negative_chunk_sizes(text: str, size: int) -> None:
    """Ensure that safe tokenization raises an error on negative chunk sizes."""

    class InvalidTokenizer(Tokenizer):
        @override
        def chunk(self, text: str) -> Iterable[int]:
            """Negative chunk size."""

            def _bad_implementation(_: str) -> Iterable[int]:
                yield size

            yield from _bad_implementation(text)

    with pytest.raises(ValueError, match="Invalid size"):
        list(InvalidTokenizer()(text, safe=True))
    list(InvalidTokenizer()(text, safe=False))


@pytest.mark.parametrize("exceed", [True, False])
@given(text=st.text(st.characters(), min_size=2))
def test_safes_tokenization_raises_on_chunks_not_covering_the_text(
    text: str, *, exceed: bool
) -> None:
    """Ensure that safe tokenization raises an error on chunks exceeding text length."""

    class InvalidTokenizer(Tokenizer):
        @override
        def chunk(self, text: str) -> Iterable[int]:
            """Negative chunk size."""
            if exceed:
                yield from (len(text), 1)
            else:
                yield len(text) - 1

    with pytest.raises(ValueError, match=r"Invalid token coverage"):
        list(InvalidTokenizer()(text, safe=True))
    list(InvalidTokenizer()(text, safe=False))


@given(text=st.text(st.characters(), min_size=2))
def test_tokenizer_build_token_skip(text: str) -> None:
    """Ensures that build_token is properly used - skip tokens."""

    class SkipTokenizer(Tokenizer):
        @override
        def build_token(self, *, size: int, text: str, offset: int) -> Token | None:
            """Implementation the skips every other character."""
            return (
                super().build_token(size=size, text=text, offset=offset)
                if offset % 2 == 1
                else None
            )

    tokens = list(SkipTokenizer()(text))
    for idx, char in enumerate(text):
        if idx % 2 == 1:
            assert char == tokens[idx // 2].value


@given(text=st.text(st.characters(), min_size=2))
def test_tokenizer_build_token_modify(text: str) -> None:
    """Ensures that build_token is properly used."""

    class KeyModificationTokenizer(Tokenizer):
        @override
        def build_token(self, *, size: int, text: str, offset: int) -> Token | None:
            """Implementation the skips every other character."""
            base_token = super().build_token(size=size, text=text, offset=offset)
            return (
                Token(
                    key="A different key",
                    value=base_token.value,
                    features=base_token.features,
                )
                if base_token is not None
                else None
            )

    tokens = KeyModificationTokenizer()(text)
    for char, token in zip(text, tokens, strict=True):
        assert token.value == char
        assert token.key == "A different key"
