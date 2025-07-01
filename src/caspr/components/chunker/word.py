from typing import override

from caspr.components.chunker.pattern import PatternChunker
from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN


class WordChunker(PatternChunker):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self) -> None:
        super().__init__(pattern=SPLIT_ON_WHITESPACE_PATTERN)

    @override
    def validate_chunk(self, chunk: str, text: str, offset: int) -> None:
        if chunk.isspace():
            if len(chunk) != 1:
                msg = "Whitespace chunks must be individual characters."
                raise ValueError(msg)
        elif any(char.isspace() for char in chunk):
            msg = "A chunk cannot contain a whitespace character."
            raise ValueError(msg)

        return super().validate_chunk(chunk, text=text, offset=offset)
