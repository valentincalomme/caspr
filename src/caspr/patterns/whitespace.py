import re
from typing import Final

SPLIT_ON_WHITESPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\w+|\s|[^\w\s]")
r"""Pattern used to split on whitespaces and punctuation.

It matches strings that are either:
- \w+ matches any word (sequence of alphanumeric characters and underscores).
- \s matches any whitespace characters (spaces, tabs, newlines).
- [^\w\s] matches anything that isn't a character or a whitespace (i.e. punctuation)
"""
