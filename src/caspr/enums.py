from enum import Enum


class SpecialToken(str, Enum):
    """Enum of special tokens used throughout CASPr."""

    OOV = "#<OOV>"
    """Out-of-vocabulary token."""


class TokenType(str, Enum):
    """Enum of typical token types/keys encountered throughout CASPr."""

    CHARACTER = "CHARACTER"
    """A single character, e.g. 'a', '%', '1', '\n'

    It doesn't make a difference if a character is a digit, a letter, or punctuation.
    """
    WORD = "WORD"
    """A word token, meant to represent a complete word."""
    PHRASE = "PHRASE"
    """A multi-word phrase."""
    SUBWORD = "SUBWORD"
    """A sub-part of a word."""
    WINDOW = "WINDOW"
    """A window token is an arbitrary multi-character string.

    It differs from a phrase or subword in the sense that it is not intended to always
    be a part of a word, or a complete phrase. It may simply be a random window of
    characters that begin in the middle of one word and ends in the middle of another.
    """
    CONCEPT = "CONCEPT"
    """A concept is a placeholder that is meant to represent a generic idea.

    For instance, a `CONCEPT` token could be a token holding the `phone number` concept.
    Instead of its value being an actual phone number, its value is the concept.

    Concepts can also be abstract, for instance, they can represent a "greeting" or a
    "negative adjective".

    These tokens are helpful to create templated inputs when data is scarce or difficult
    to obtain due to privacy concerns. They can also be used as features.
    """
