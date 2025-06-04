from caspr.components.chunker.pattern import PatternChunker
from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN


class WordChunker(PatternChunker):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self) -> None:
        super().__init__(pattern=SPLIT_ON_WHITESPACE_PATTERN)
