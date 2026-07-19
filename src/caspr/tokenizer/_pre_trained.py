from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args, override

from tokenizers import Tokenizer as HFTokenizer

from ._base import Tokenizer

if TYPE_CHECKING:
    from collections.abc import Iterable, Set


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
    def vocabulary(self) -> Set[str]:
        return set(self.raw.get_vocab(with_added_tokens=False).keys()).difference(
            "<unk>"
        )

    @override
    def __repr__(self) -> str:
        return super().__repr__() + f"[{self.name}]"

    @staticmethod
    def supported_models() -> Iterable[PRE_TRAINED_MODELS]:
        yield from get_args(PRE_TRAINED_MODELS)


PRE_TRAINED_MODELS = Literal[
    "albert-base-v2",
    "albert-large-v2",
    "allenai/eleuther-ai-gpt-neox-20b-pii-special",
    "allenai/longformer-base-4096",
    "allenai/longformer-large-4096",
    "allenai/meta-llama-pii-special",
    "bert-base-cased",
    "bert-base-multilingual-cased",
    "bert-base-uncased",
    "camembert-base",
    "distilbert-base-cased",
    "distilbert-base-uncased",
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
    "microsoft/layoutlm-base-uncased",
    "microsoft/layoutlm-large-uncased",
    "nvidia/megatron-bert-cased-345m",
    "nvidia/megatron-bert-uncased-345m",
    "openai/clip-vit-base-patch16",
    "openai/clip-vit-large-patch14",
    "roberta-base",
    "roberta-large",
    "t5-base",
    "t5-large",
    "t5-small",
    "xlm-roberta-base",
    "xlm-roberta-large",
    "xlnet-base-cased",
    "xlnet-large-cased",
    "ybelkada/japanese-dummy-tokenizer",
    "ZombitX64/Thaitokenizer",
]
