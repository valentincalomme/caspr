from collections.abc import Collection
from functools import lru_cache
from typing import override

from caspr.components.featurizer.base import Featurizer
from caspr.enums import TokenType
from caspr.token import Feature, Token


class SimpleFeaturizer(Featurizer):
    """A simple featurizer generates a simple set of features on the fly."""

    @override
    def featurize(self, token: Token) -> Collection[Feature]:
        """Generate simple features."""
        return __featurize(token)


@lru_cache
def __featurize(token: Token) -> Collection[Feature]:
    """Add features to a token.

    - Words:
        stem

    - Characters:
        is_digit, is_vowel, is_lowercase, is_uppercase, has_accent, stem,

    - Window:
        whitespace_info: begins_with, ends_with, includes


    """
    features: set[Feature] = set()

    match token.key:
        case TokenType.WORD:
            ...
        case TokenType.CHARACTER:
            ...
        case _:
            ...

    return features
