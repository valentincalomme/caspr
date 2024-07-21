from collections.abc import Collection
from functools import lru_cache

from caspr.enums import FeatureKey, TokenKey
from caspr.token import Feature, Token

from .abc import Featurizer


class SimpleFeaturizer(Featurizer):
    """A simple featurizer generates a simple set of features on the fly."""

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
        case TokenKey.WORD:
            ...
        case TokenKey.CHARACTER:
            ...
        case _:
            ...

    features.add(
        Feature(
            key=FeatureKey.LENGTH,
            value=Token(key=FeatureKey.LENGTH, value=str(len(token.value))),
        )
    )

    return features
