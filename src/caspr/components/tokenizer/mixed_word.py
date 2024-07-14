from collections.abc import Sequence

from caspr.components.abc.tokenizer import Tokenizer
from caspr.constants import TokenType
from caspr.token import Token


class MixedTokenizer(Tokenizer):
    """A mixed word tokenizer maps text to different token types.

    A mixed word tokenizer essentially maps everything to a character token, unless
    certain parts of the input are recognized based on particular patterns.
    """

    def tokenize(self, text: str) -> Sequence[Token]:
        """Split text into word tokens by splitting them on whitespaces."""
        return [Token(key=TokenType.WORD, value=word) for word in text.split()]

    def reconstruct(self, tokens: Sequence[Token]) -> str:
        """Reconstruct the input string by joining the token values back together."""
        return "".join(token.value for token in tokens)
