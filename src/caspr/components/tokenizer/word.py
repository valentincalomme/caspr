from typing import override

from caspr.components.tokenizer.pattern import PatternTokenizer
from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN


class WordTokenizer(PatternTokenizer):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self) -> None:
        super().__init__(pattern=SPLIT_ON_WHITESPACE_PATTERN)

    @override
    def validate(self, chunk: str, text: str, offset: int) -> None:
        if chunk.isspace():
            if len(chunk) != 1:
                msg = "Whitespace chunks must be individual characters."
                raise ValueError(msg)
        elif any(char.isspace() for char in chunk):
            msg = "A chunk cannot contain a whitespace character."
            raise ValueError(msg)

        return super().validate(chunk, text=text, offset=offset)
