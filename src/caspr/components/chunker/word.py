from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN

from .pattern import PatternChunker


class WordChunker(PatternChunker):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self) -> None:
        super().__init__(pattern=SPLIT_ON_WHITESPACE_PATTERN)
