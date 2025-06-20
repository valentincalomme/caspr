from typing import override

from caspr.components.featurizer.base import Featurizer
from caspr.token import SpanToken, Token


class SimpleFeaturizer(Featurizer):
    """A simple featurizer generates feature-free tokens."""

    @override
    def featurize(self, text: str) -> Token:
        """Create a feature-free token."""
        return SpanToken(value=text)
