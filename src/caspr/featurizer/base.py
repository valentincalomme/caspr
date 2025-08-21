import sys
from abc import ABC, abstractmethod
from collections.abc import MutableMapping
from typing import override

from caspr.token import Token


class Featurizer(ABC):
    """A featurizer turns strings into featurized tokens."""

    def __call__(self, text: str) -> Token:
        """Turn a string into a featurized token."""
        return self.featurize(text)

    @abstractmethod
    def featurize(self, text: str) -> Token:
        """Turn a string into a featurized token."""


class CachedFeaturizer(Featurizer):
    """A featurizer with a caching mechanism."""

    def __init__(
        self,
        cache: MutableMapping[str, Token] | None = None,
        max_cache_size: int | None = None,
    ) -> None:
        self.__cache: MutableMapping[str, Token] = cache or {}
        self.__max_cache_size = max_cache_size or sys.maxsize

        if len(self.__cache) > self.__max_cache_size:
            msg = "The provided cache cannot be larger than the maximum cache size."
            raise ValueError(msg)

    @override
    def __call__(self, text: str) -> Token:
        """Turn a string into a featurized token."""
        if text in self.__cache:
            return self.__cache[text]

        token = super().__call__(text)

        if len(self.__cache) < self.__max_cache_size:
            self.__cache[text] = token

        return token

    @abstractmethod
    @override
    def featurize(self, text: str) -> Token:
        """Turn a string into a featurized token."""
