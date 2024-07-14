from abc import ABC, abstractmethod
from collections.abc import Iterable

from caspr.token import Token


class Tokenizer(ABC):
    """A tokenizer is responsible to parse strings into sequences of tokens."""

    def __call__(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens.

        Args:
            text (str): Input text

        Returns:
            Iterable[Token]: An iterable of tokens.
        """
        return self.tokenize(text)

    @abstractmethod
    def tokenize(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens.

        NOTE: this method isn't meant to be called directly. Instead, use the
            `Tokenizer` object itself as a callable. This will ensure that potential
            validation can be run.

        Args:
            text (str): Input text

        Returns:
            Iterable[Token]: An iterable of tokens.
        """

    @abstractmethod
    def reconstruct(self, tokens: Iterable[Token]) -> str:
        """Reconstruct the input given a sequence of tokens.

        Args:
            tokens (Iterable[Token]): An iterable of tokens.

        Returns:
            str: The reconstructed input string.
        """
