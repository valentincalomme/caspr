from collections.abc import Iterable

import hypothesis.strategies as st
import pytest
from hypothesis import given

from caspr.components.tokenizer import (
    PreTrainedTokenizer,
    RandomTokenizer,
    Tokenizer,
    WindowTokenizer,
    WordTokenizer,
)


@pytest.mark.parametrize(
    "tokenizer",
    [
        WordTokenizer(),
        WindowTokenizer(window_size=2),
        WindowTokenizer(window_size=2, offset=1),
        RandomTokenizer(max_length=2),
        RandomTokenizer(max_length=1),
        RandomTokenizer(min_length=100, max_length=200),
        PreTrainedTokenizer("albert-base-v2"),
        PreTrainedTokenizer("albert-large-v2"),
        PreTrainedTokenizer("allenai/longformer-base-4096"),
        PreTrainedTokenizer("allenai/longformer-large-4096"),
        PreTrainedTokenizer("bert-base-cased"),
        PreTrainedTokenizer("bert-base-multilingual-cased"),
        PreTrainedTokenizer("bert-base-uncased"),
        PreTrainedTokenizer("camembert-base"),
        PreTrainedTokenizer("distilbert-base-cased"),
        PreTrainedTokenizer("distilbert-base-uncased"),
        PreTrainedTokenizer("EleutherAI/gpt-j-6B"),
        PreTrainedTokenizer("EleutherAI/gpt-neo-125M"),
        PreTrainedTokenizer("facebook/bart-base"),
        PreTrainedTokenizer("facebook/bart-large"),
        PreTrainedTokenizer("facebook/blenderbot-1B-distill"),
        PreTrainedTokenizer("facebook/blenderbot-400M-distill"),
        PreTrainedTokenizer("funnel-transformer/medium"),
        PreTrainedTokenizer("funnel-transformer/small"),
        PreTrainedTokenizer("google/electra-base-discriminator"),
        PreTrainedTokenizer("google/electra-small-discriminator"),
        PreTrainedTokenizer("google/mobilebert-uncased"),
        PreTrainedTokenizer("google/rembert"),
        PreTrainedTokenizer("gpt2-large"),
        PreTrainedTokenizer("gpt2-medium"),
        PreTrainedTokenizer("gpt2"),
        PreTrainedTokenizer("microsoft/layoutlm-base-uncased"),
        PreTrainedTokenizer("microsoft/layoutlm-large-uncased"),
        PreTrainedTokenizer("nvidia/megatron-bert-cased-345m"),
        PreTrainedTokenizer("nvidia/megatron-bert-uncased-345m"),
        PreTrainedTokenizer("openai/clip-vit-base-patch16"),
        PreTrainedTokenizer("openai/clip-vit-large-patch14"),
        PreTrainedTokenizer("roberta-base"),
        PreTrainedTokenizer("roberta-large"),
        PreTrainedTokenizer("t5-base"),
        PreTrainedTokenizer("t5-large"),
        PreTrainedTokenizer("t5-small"),
        PreTrainedTokenizer("xlm-roberta-base"),
        PreTrainedTokenizer("xlm-roberta-large"),
        PreTrainedTokenizer("xlnet-base-cased"),
        PreTrainedTokenizer("xlnet-large-cased"),
    ],
    ids=str,
)
class TokenizerTests:  # noqa: D101
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(" ", id="Single whitespace"),
            pytest.param(".", id="Single punctuation"),
            pytest.param("", id="Empty string"),
            pytest.param("\r\n", id="Multiple whitespaces"),
            pytest.param("😀", id="Emoji"),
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
    def unit_tests(tokenizer: Tokenizer, text: str) -> None:
        """Checks simple scenarios with a tokenizer."""
        tokenizer(text)

    @staticmethod
    @given(text=st.text())
    def edge_tests(tokenizer: Tokenizer, text: str) -> None:
        """Checks simple scenarios with a tokenizer."""
        tokenizer(text)


@pytest.mark.parametrize(
    ("text", "chunks"),
    [
        ("!", ["!"]),
        ("Hello!", ["H", "e", "l", "l", "o", "!"]),
        ("", []),
        ("  ", [" ", " "]),
        (" \t", [" ", "\t"]),
    ],
)
def simple_tokenization_tests(text: str, chunks: Iterable[str]) -> None:
    """Checks simple scenarios with a default tokenizer."""
    tokenizer = Tokenizer()
    if list(chunks) != [token.value for token in tokenizer(text)]:
        msg = "Tokenizer returned unexpected chunks"
        raise ValueError(msg)
