"""Tests related to the default tokenizer."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from caspr.token import Token
from caspr.tokenizer import PreTrainedTokenizer, Tokenizer
from tests.strategies.tokenizer import tokenizers

if TYPE_CHECKING:
    from collections.abc import Iterable
# "lorem لا بسم الله ipsum 你好1234你好"


@settings(suppress_health_check=[HealthCheck.too_slow])
@example(
    text="لا بسم الله 你好1234你好", tokenizer=PreTrainedTokenizer("camembert-base")
).via("This example ensures full code coverage.")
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


@pytest.mark.parametrize("size", [-1, 0])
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
def test_safe_tokenization_raises_on_chunks_not_covering_the_text(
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
