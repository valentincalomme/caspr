import string
import unicodedata
from pathlib import Path

from caspr.utils.unicode import extract_character_type

if __name__ == "__main__":
    unicode_characters = []
    for code_point in range(0x110000):
        try:
            char = chr(code_point)
            unicodedata.name(char)
            unicode_characters.append(char)
        except Exception:  # noqa: BLE001
            ...

    Path("unicode_characters.txt").write_text(
        "\n".join(
            " ~ ".join(
                [
                    character,
                    extract_character_type(character),
                    unicodedata.name(character),
                ],
            )
            for character in unicode_characters
            if (
                character.isspace()
                + character.isalpha()
                + character.isdigit()
                + (character in string.punctuation)
            )
            == 1
        ),
        encoding="utf-8",
    )
