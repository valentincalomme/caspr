from abc import ABC, abstractmethod
from collections.abc import Iterable

from caspr.token import Token


class Chunker(ABC):
    """A chunker is responsible to parse strings into sequences of tokens.

    A chunker has essentially two responsibilities:
    - How to split the string into substrings
    - What type of tokens each substring becomes
    """

    def __call__(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens.

        Args:
            text (str): Input text

        Returns:
            Iterable[Token]: An iterable of tokens.
        """
        if text == "":
            return []
        return self.chunk(text)

    @abstractmethod
    def chunk(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens.

        NOTE: this method isn't meant to be called directly. Instead, use the
            `Chunker` object itself as a callable. This will ensure that potential
            validation or overarching logic can be run.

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
