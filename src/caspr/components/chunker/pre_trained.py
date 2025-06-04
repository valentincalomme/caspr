import operator
from collections.abc import Iterable
from typing import override

from tokenizers import Tokenizer

from .base import Chunker


class PreTrainedChunker(Chunker):
    """A pre-trained chunker splits text using pre-trained tokenizers."""

    __slots__ = ("__path", "__tokenizer")

    def __init__(self, /, path: str) -> None:
        """Initialize the chunker with a pre-trained tokenization model."""
        self.__path = path
        self.__tokenizer: Tokenizer = Tokenizer.from_pretrained(self.__path)

    def __str__(self) -> str:
        return super().__str__() + f"[{self.__path}]"

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into tokens based on the pre-trained tokenizer."""
        for start, end in sorted(
            {
                (idx, idx + 1)
                for idx, character in enumerate(text)
                if character.isspace()
            }.union(
                (
                    start + (len(chunk) - len(chunk.lstrip())),
                    end - (len(chunk) - len(chunk.rstrip())),
                )
                for start, end in self.__tokenizer.encode(text).offsets
                if len(chunk := text[start:end]) > 0
            ),
            key=operator.itemgetter(0),
        ):
            yield text[start:end]
