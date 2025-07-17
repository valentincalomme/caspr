from abc import ABC, abstractmethod

from caspr.token import Token


class Featurizer(ABC):
    """A featurizer turns strings into featurized tokens."""

    def __call__(self, text: str) -> Token:
        """Turn a string into a featurized token."""
        return self.featurize(text)

    @abstractmethod
    def featurize(self, text: str) -> Token:
        """Turn a string into a featurized token."""
