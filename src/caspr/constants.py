from enum import Enum


class SpecialToken(str, Enum):
    """List of special tokens used throughout CASPr."""

    OOV = "#<OOV>"
    """Out-of-vocabulary token."""
