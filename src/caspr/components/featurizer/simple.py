from collections.abc import Collection
from functools import lru_cache

from caspr.enums import TokenType
from caspr.token import Feature, Token

from .abc import Featurizer


class SimpleFeaturizer(Featurizer):
    """A simple featurizer generates a simple set of features on the fly."""

    def featurize(self, token: Token) -> Collection[Feature]:
        """Generate simple features."""
        return __featurize(token)


@lru_cache
def __featurize(token: Token) -> Collection[Feature]:
    features: set[Feature] = set()

    match token.key:
        case TokenType.WORD:
            ...
        case TokenType.CHARACTER:
            ...
        case _:
            ...

    return features
