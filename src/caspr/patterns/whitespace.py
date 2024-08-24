import re
from typing import Final

SPLIT_ON_WHITESPACE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(\s|[^\w\s]|[^\W_]+)",
)
r"""Pattern used to split on whitespaces.

It matches strings that are either:
- whitespaces (\s)
- consecutive characters not containing whitespaces (\S+)
"""
