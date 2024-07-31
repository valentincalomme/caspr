from collections.abc import Iterable

from caspr.enums import TokenKey
from caspr.token import Token

from .abc import Chunker


class CharacterChunker(Chunker):
    """A character chunker is meant to split text into character tokens.

    To remain lossless, every character, including whitespaces are split.
    """

    def chunk(self, text: str) -> Iterable[Token]:
        """Split text into character tokens."""
        return (Token(key=TokenKey.CHARACTER, value=x, length=len(x)) for x in text)

    def reconstruct(self, tokens: Iterable[Token]) -> str:
        """Reconstruct the input string given an iterable of tokens.

        Args:
            tokens (Iterable[Token]): Iterable of tokens

        Returns:
            str: Reconstructed input string
        """
        return "".join(token.value for token in tokens)
