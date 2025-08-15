import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.components.tokenizer import (
    PatternTokenizer,
    PreTrainedTokenizer,
    RandomTokenizer,
    Tokenizer,
    WindowTokenizer,
    WordTokenizer,
)

from .pre_trained import SUPPORTED_TOKENIZERS

IMPLS = (
    [Tokenizer()]
    + [WordTokenizer()]
    + [PatternTokenizer(r"[\s\S]")]
    + [WindowTokenizer(window_size=2), WindowTokenizer(window_size=2, offset=1)]
    + [
        RandomTokenizer(max_length=2),
        RandomTokenizer(max_length=1),
        RandomTokenizer(min_length=100, max_length=200),
    ]
    + [PreTrainedTokenizer(supported) for supported in SUPPORTED_TOKENIZERS]
)


@pytest.mark.parametrize("tokenizer", IMPLS, ids=str)
class TokenizerTests:
    """Tests that every `Tokenizer` implementation must pass."""

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(" ", id="Single whitespace"),
            pytest.param(".", id="Single punctuation"),
            pytest.param("", id="Empty string"),
            pytest.param("\r\n", id="Multiple whitespaces"),
            pytest.param("Multi\nline\n\nexample\r\n", id="Multiple lines"),
            pytest.param("😀", id="Emoji"),
            pytest.param("😀⚡️📋☝️", id="Multiple emojis"),
            pytest.param("A", id="Single character"),
            pytest.param("Chào thế giới", id="Script: Vietnamese"),
            pytest.param("Hello world", id="Script: Latin"),
            pytest.param("Hello", id="Single word"),
            pytest.param("Καλημέρα σας", id="Script: Greek"),
            pytest.param("Привет мир", id="Script: Cyrillic / Russian"),
            pytest.param("Բարեւ աշխարհ", id="Script: Armenian"),
            pytest.param("שלום עולם", id="Script: Hebrew"),
            pytest.param("سلام دنیا", id="Script: Persian"),
            pytest.param("مرحبا بك", id="Script: Arabic"),
            pytest.param("नमस्ते दुनिया", id="Script: Hindi / Devanagari"),
            pytest.param("ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ", id="Script: Gurmukhi / Punjabi"),
            pytest.param("สบายดีไหม", id="Script: Lao/Thai"),
            pytest.param("สวัสดี โลก", id="Script: Thai"),
            pytest.param("안녕하세요 세계", id="Script: Korean"),
            pytest.param("こんにちは 世界", id="Script: Japanese"),
            pytest.param("你好，世界", id="Script: Chinese"),  # noqa: RUF001
        ],
    )
    @staticmethod
    def lossless_test(tokenizer: Tokenizer, text: str) -> None:
        """Ensures that the original string can be reconstructed from the tokens."""
        validate_losslessness(tokenizer, text)

    @staticmethod
    @given(text=st.text())
    def hypothesis_lossless_test(tokenizer: Tokenizer, text: str) -> None:
        """Checks simple scenarios with a tokenizer."""
        validate_losslessness(tokenizer, text)


def validate_losslessness(tokenizer: Tokenizer, text: str) -> None:
    """Ensures that the original string can be reconstructed from the tokens."""
    tokens = list(tokenizer(text))

    if any(token.value == "" for token in tokens):
        msg = "Empty token is not allowed."
        raise ValueError(msg)

    if "".join(token.value for token in tokenizer(text)) != text:
        msg = "Tokenization wasn't lossless."
        raise ValueError(msg)
