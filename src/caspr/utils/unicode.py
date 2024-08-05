"""Utilities regarding unicode characters."""

import string
import unicodedata
from collections.abc import Generator

from caspr.enums import TokenKey


def extract_character_type(character: str) -> TokenKey | str:
    """Extract the type of token from the character."""
    # Handle common cases first
    for check, return_value in __character_checks(character):
        if check:
            return return_value
    # Return a generic token key if the name doesn't match the specific categories
    return TokenKey.CHARACTER


def __character_checks(
    character: str,
) -> Generator[tuple[bool, TokenKey | str], None, None]:
    """Checks on a character and the token type if the check is true."""
    yield character.isspace(), TokenKey.WHITESPACE
    yield character.isdigit(), TokenKey.NUMBER
    yield character in string.punctuation, TokenKey.PUNCTUATION

    try:
        name = unicodedata.name(character)
    except ValueError:
        yield True, TokenKey.CHARACTER

    yield "LINEAR B" in name, "LINEAR-B_CHARACTER"
    yield "LETTER" in name, name.split()[0] + "_CHARACTER"
    yield "CJK UNIFIED IDEOGRAPH" in name, "CJK_CHARACTER"
