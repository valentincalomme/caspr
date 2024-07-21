"""Util methods used to generate features."""

from caspr.enums import Case, CharacterType


def get_character_type(character: str) -> CharacterType:
    """Return the character type of a string.

    Args:
        character (str): Input character

    Returns:
        CharacterType: Its type (i.e. alphabetic, numeric, etc.)
    """
    if character.isalpha():
        return CharacterType.ALPHABETIC
    if character.isnumeric():
        return CharacterType.NUMERIC
    if character.isspace():
        return CharacterType.WHITESPACE

    return CharacterType.UNKNOWN


def get_case(text: str) -> Case:
    """Return the case of a particular piece of text."""
    return Case.UPPER if text.isupper() else Case.LOWER
