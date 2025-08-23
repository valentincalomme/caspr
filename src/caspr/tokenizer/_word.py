import re
from typing import Final

from caspr.tokenizer._pattern import PatternTokenizer

SPLIT_ON_WHITESPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\w+|\s|[^\w\s]")
r"""Pattern used to split on whitespaces and punctuation.

It matches strings that are either:
- \w+ matches any word (sequence of alphanumeric characters and underscores).
- \s matches any whitespace characters (spaces, tabs, newlines).
- [^\w\s] matches anything that isn't a character or a whitespace (i.e. punctuation)
"""


class WordTokenizer(PatternTokenizer):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self) -> None:
        super().__init__(pattern=SPLIT_ON_WHITESPACE_PATTERN)
        """NOTE: using a regex pattern ends up being faster."""
