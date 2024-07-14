from abc import ABC, abstractmethod
from collections.abc import Sequence

from caspr.token import Token


class Tokenizer(ABC):
    """A tokenizer is responsible to parse strings into sequences of tokens."""

    def __call__(self, text: str) -> Sequence[Token]:
        """Turn text input into an iterable of tokens.

        Args:
            text (str): Input text

        Returns:
            Sequence[Token]: An iterable of tokens.
        """
        return self.tokenize(text)

    @abstractmethod
    def tokenize(self, text: str) -> Sequence[Token]:
        """Turn text input into an iterable of tokens.

        NOTE: this method isn't meant to be called directly. Instead, use the
            `Tokenizer` object itself as a callable. This will ensure that potential
            validation can be run.

        Args:
            text (str): Input text

        Returns:
            Sequence[Token]: An iterable of tokens.
        """

    @abstractmethod
    def reconstruct(self, tokens: Sequence[Token]) -> str:
        """Reconstruct the input given a sequence of tokens.

        Args:
            tokens (Sequence[Token]): An iterable of tokens.

        Returns:
            str: The reconstructed input string.
        """
