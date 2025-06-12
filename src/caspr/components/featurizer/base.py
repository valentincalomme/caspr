from abc import ABC, abstractmethod

from caspr.token import Token


class Featurizer(ABC):
    """A featurizer turns strings into featurized tokens."""

    def __call__(self, text: str) -> Token:
        """Turn a string into a featurized token."""
        return self.featurize(text)

    @abstractmethod
    def featurize(self, text: str) -> Token:
        """Turn a string into a featurized token.

        NOTE: this method isn't meant to be called directly. Instead, use the
            `Featurizer` object itself as a callable. This will ensure that potential
            validation can be run.
        """
