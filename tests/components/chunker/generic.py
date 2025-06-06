import hypothesis.strategies as st
import pytest
from hypothesis import given

from caspr.components.chunker import (
    CharacterChunker,
    Chunker,
    PreTrainedChunker,
    RandomChunker,
    WindowChunker,
    WordChunker,
)


@pytest.mark.parametrize(
    "chunker",
    [
        CharacterChunker(),
        WordChunker(),
        WindowChunker(window_size=2),
        WindowChunker(window_size=2, offset=1),
        RandomChunker(max_length=2),
        RandomChunker(max_length=1),
        RandomChunker(min_length=100, max_length=200),
        PreTrainedChunker("albert-base-v2"),
        PreTrainedChunker("albert-large-v2"),
        PreTrainedChunker("allenai/longformer-base-4096"),
        PreTrainedChunker("allenai/longformer-large-4096"),
        PreTrainedChunker("bert-base-cased"),
        PreTrainedChunker("bert-base-multilingual-cased"),
        PreTrainedChunker("bert-base-uncased"),
        PreTrainedChunker("camembert-base"),
        PreTrainedChunker("distilbert-base-cased"),
        PreTrainedChunker("distilbert-base-uncased"),
        PreTrainedChunker("EleutherAI/gpt-j-6B"),
        PreTrainedChunker("EleutherAI/gpt-neo-125M"),
        PreTrainedChunker("facebook/bart-base"),
        PreTrainedChunker("facebook/bart-large"),
        PreTrainedChunker("facebook/blenderbot-1B-distill"),
        PreTrainedChunker("facebook/blenderbot-400M-distill"),
        PreTrainedChunker("funnel-transformer/medium"),
        PreTrainedChunker("funnel-transformer/small"),
        PreTrainedChunker("google/electra-base-discriminator"),
        PreTrainedChunker("google/electra-small-discriminator"),
        PreTrainedChunker("google/mobilebert-uncased"),
        PreTrainedChunker("google/rembert"),
        PreTrainedChunker("gpt2-large"),
        PreTrainedChunker("gpt2-medium"),
        PreTrainedChunker("gpt2"),
        PreTrainedChunker("microsoft/layoutlm-base-uncased"),
        PreTrainedChunker("microsoft/layoutlm-large-uncased"),
        PreTrainedChunker("nvidia/megatron-bert-cased-345m"),
        PreTrainedChunker("nvidia/megatron-bert-uncased-345m"),
        PreTrainedChunker("openai/clip-vit-base-patch16"),
        PreTrainedChunker("openai/clip-vit-large-patch14"),
        PreTrainedChunker("roberta-base"),
        PreTrainedChunker("roberta-large"),
        PreTrainedChunker("t5-base"),
        PreTrainedChunker("t5-large"),
        PreTrainedChunker("t5-small"),
        PreTrainedChunker("xlm-roberta-base"),
        PreTrainedChunker("xlm-roberta-large"),
        PreTrainedChunker("xlnet-base-cased"),
        PreTrainedChunker("xlnet-large-cased"),
    ],
    ids=str,
)
class ChunkerTests:  # noqa: D101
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
    def unit_tests(chunker: Chunker, text: str) -> None:
        """Checks simple scenarios with a chunker."""
        chunker.validate(text, chunker(text))

    @staticmethod
    @given(text=st.text())
    def edge_tests(chunker: Chunker, text: str) -> None:
        """Checks simple scenarios with a chunker."""
        chunker.validate(text, chunker(text))
