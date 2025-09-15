from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args, override

from tokenizers import Tokenizer as HFTokenizer

from ._base import Tokenizer

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


class PreTrainedTokenizer(Tokenizer):
    """Split text with a pre-trained Hugging Face tokenizer."""

    __slots__ = ("__name", "__path", "__tokenizer")

    cache_folder = Path(".cache/tokenizers")

    def __init__(
        self,
        /,
        path: PRE_TRAINED_MODELS | Path | str,
        *,
        cached: bool = True,
        index: Path | None = None,
    ) -> None:
        """If `cached`, the tokenizer will be fetched from the cache, if available."""
        self.__name = path

        self.__path = Path(
            self.__name
            if not (
                cached_path := (self.cache_folder / self.__name).with_suffix(".json")
            ).exists()
            or not cached
            else cached_path
        )

        self.__tokenizer = self.load(index=index)

        if cached and not cached_path.exists():
            cached_path.parent.mkdir(parents=True, exist_ok=True)
            self.__tokenizer.save(cached_path.as_posix())

    def load(self, *, index: Path | None = None) -> HFTokenizer:
        """Load a pre-trained tokenizer."""
        identifier = (index or Path()) / self.__path
        return (
            HFTokenizer.from_file(identifier.with_suffix(".json").as_posix())
            if identifier.with_suffix(".json").exists()
            else HFTokenizer.from_pretrained(identifier.as_posix())
        )

    @property
    def name(self) -> str:
        """The name of the pre-trained tokenizer."""
        return str(self.__name)

    @property
    def raw(self) -> HFTokenizer:
        """The internal, raw, pre-trained tokenizer."""
        return self.__tokenizer

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Chunks the text input using a pre-trained tokenizer."""
        # We first compute the token-spans defined by the pre-trained tokenizer
        spans = self.__tokenizer.encode(text).offsets

        # For each character in the input sentence, we define the spans that include it
        coverage = {
            index: covered
            for index in range(len(text))
            if (
                covered := {
                    range(start, end) for start, end in spans if start <= index < end
                }
            )
        }

        # We then dynamically go through the input text
        idx = 0
        while idx < len(text):
            # The next chunk is the intersection of all spans covering that character
            span = set.intersection(*map(set, coverage.get(idx, [set()]))).union({idx})
            # If no spans cover the character, it will default to 1-character span
            idx += (chunk_size := 1 + max(span) - idx)
            yield chunk_size

    @property
    def vocabulary(self) -> Mapping[str, int]:
        return dict(self.raw.get_vocab(with_added_tokens=False))

    @override
    def __repr__(self) -> str:
        return super().__repr__() + f"[{self.name}]"

    @staticmethod
    def supported_models() -> Iterable[PRE_TRAINED_MODELS]:
        yield from get_args(PRE_TRAINED_MODELS)


PRE_TRAINED_MODELS = Literal[
    "abakirci/admbkrc-turkish-tokenizer",
    "Adiii143/code-search-net-tokenizer",
    "alakxender/bert-fast-dhivehi-tokenizer-extended",
    "albert-base-v2",
    "albert-large-v2",
    "aliarda/turkish_tokenizer_256k",
    "aliarda/turkish_tokenizer",
    "allenai/eleuther-ai-gpt-neox-20b-pii-special",
    "allenai/longformer-base-4096",
    "allenai/longformer-large-4096",
    "allenai/meta-llama-pii-special",
    "aloobun/IN-Llama-3-Tokenizer",
    "BEE-spoke-data/claude-tokenizer-forT5",
    "bert-base-cased",
    "bert-base-multilingual-cased",
    "bert-base-uncased",
    "Bochkov/bvv241-2-3-random",
    "Bochkov/bvv241-2-3",
    "Bochkov/bvv241-abs",
    "Bochkov/bvv241-nemo",
    "bxod/Llama-3.2-1B-Instruct-uz",
    "bxod/Llama-3.2-3B-Instruct-uz",
    "camembert-base",
    "charanhu/kannada-tokenizer",
    "deshanksuman/romanized-sinhala-tokenizer",
    "distilbert-base-cased",
    "distilbert-base-uncased",
    "dn-gh/gpt2_pubmed_tokenizer",
    "dustalov/wikitext-wordlevel",
    "EleutherAI/gpt-j-6B",
    "EleutherAI/gpt-neo-125M",
    "facebook/bart-base",
    "facebook/bart-large",
    "facebook/blenderbot-1B-distill",
    "facebook/blenderbot-400M-distill",
    "funnel-transformer/medium",
    "funnel-transformer/small",
    "google/electra-base-discriminator",
    "google/electra-small-discriminator",
    "google/mobilebert-uncased",
    "google/rembert",
    "gpt2-large",
    "gpt2-medium",
    "gpt2",
    "Hailay/geez-tokenizer",
    "helmo/code-search-net-multilang-tokenizer",
    "if001/sentencepiece_ja",
    "InterwebAlchemy/PGNTokenizer",
    "ldilov/llama2-bg-tokenizer",
    "LocalDoc/az-en-unigram-tokenizer-50k",
    "loim/whiff-tokenizer-12k",
    "maverickweyunga/Sarufi",
    "metythorn/xlm-roberta-tokenizer-100k",
    "metythorn/xlm-roberta-tokenizer-10k",
    "metythorn/xlm-roberta-tokenizer-50k",
    "microsoft/layoutlm-base-uncased",
    "microsoft/layoutlm-large-uncased",
    "mishmish66/throwing_fast",
    "mishmish66/trying-fast",
    "mrcha033/YunMin-tokenizer-96k",
    "nilq/baby-tokenizer-uncased",
    "nilq/baby-tokenizer",
    "Noctiro/Randeng-T5-784M-MultiTask-Chinese-with-tokenizer-json",
    "nvidia/megatron-bert-cased-345m",
    "nvidia/megatron-bert-uncased-345m",
    "openai/clip-vit-base-patch16",
    "openai/clip-vit-large-patch14",
    "Ornaments/72k-Bilingual-BBPE-TK-SPM-Identity",
    "Ornaments/72k-TK-BBPE-HF",
    "physical-intelligence/fast",
    "pszemraj/claude-tokenizer-mlm",
    "pszemraj/sail-slimpajama-6B-32768-BPE-tokenizer",
    "radlab/polish-fast-tokenizer",
    "riotu-lab/Aranizer-PBE-32k",
    "roberta-base",
    "roberta-large",
    "sachin6624/sachin-gpt2-tokenizer",
    "Saiteja/telugu-bpe",
    "Saxo/llama2_Linkbricks_korean_tokenzier_stem1",
    "Saxo/llama3_Linkbricks_korean_tokenzier_stem1",
    "t5-base",
    "t5-large",
    "t5-small",
    "xlm-roberta-base",
    "xlm-roberta-large",
    "xlnet-base-cased",
    "xlnet-large-cased",
    "yakul259/english-bpe-tokenizer-60k",
    "yakul259/english-unigram-tokenizer-60k",
    "yakul259/english-wordpiece-tokenizer-60k",
    "yakul259/finance-bpe-tokenizer-30k",
    "yakul259/finance-unigram-tokenizer-30k",
    "yakul259/finance-wordpiece-tokenizer-30k",
    "ybelkada/japanese-dummy-tokenizer",
    "ZombitX64/Thaitokenizer",
]
