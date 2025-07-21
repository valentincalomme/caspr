from typing import override

from caspr.components.featurizer.base import CachedFeaturizer
from caspr.token import Token


class SimpleFeaturizer(CachedFeaturizer):
    """Returns feature-free tokens when no predefined value is found."""

    @override
    def featurize(self, text: str) -> Token:
        """Returns feature-free tokens when no predefined value is found."""
        return Token(key="SPAN", value=text)
