"""Utilities regarding unicode characters."""

'''
import string
import unicodedata
from collections.abc import Generator

from caspr.enums import TokenType


def extract_character_type(character: str) -> TokenType:
    """Extract the type of token from the character."""
    # Handle common cases first
    for check, return_value in __character_type_checks(character):
        if check:
            return return_value
    # Return a generic token key if the name doesn't match the specific categories
    return TokenType.CHARACTER


def __character_type_checks(
    character: str,
) -> Generator[tuple[bool, TokenType], None, None]:
    """Checks on a character and the token type if the check is true."""
    yield character.isalpha(), TokenType.ALPHABETIC
    yield character.isspace(), TokenType.WHITESPACE
    yield character.isdigit(), TokenType.NUMERIC
    yield character in string.punctuation, TokenType.PUNCTUATION


def __script_checks(
    character: str,
) -> Generator[tuple[bool, str], None, None]:
    try:
        name = unicodedata.name(character)
    except ValueError:
        yield True, "CHARACTER"

    yield "LINEAR B" in name, "LINEAR-B_CHARACTER"
    yield "LETTER" in name, name.split()[0] + "_CHARACTER"
    yield "CJK UNIFIED IDEOGRAPH" in name, "CJK_CHARACTER"
'''
