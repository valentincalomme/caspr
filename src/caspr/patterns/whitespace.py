import re
from typing import Final

SPLIT_ON_WHITESPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\S+|\s+")
r"""Pattern used to split on whitespaces.

It matches strings that are either:
- consecutive whitespaces (\s+)
- consecutive characters not containing whitespaces (\S+)
"""
