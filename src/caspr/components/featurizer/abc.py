from abc import ABC, abstractmethod
from collections.abc import Collection

from caspr.errors import FeatureError
from caspr.token import Feature, Token


class Featurizer(ABC):
    """A featurizer is responsible to add features to a token."""

    def __call__(self, token: Token) -> Token:
        """Add features to a token.

        Args:
            token (Token): Original token, without features

        Raises:
            FeatureError: If the token already has features

        Returns:
            Token: the token including its features
        """
        if len(token.features) > 0:
            message = "Attempted to featurize a token with existing features"
            raise FeatureError(message)

        return Token(
            key=token.key,
            value=token.value,
            features=list(self.featurize(token)),
        )

    @abstractmethod
    def featurize(self, token: Token) -> Collection[Feature]:
        """Generate features based on a token.

        NOTE: this method isn't meant to be called directly. Instead, use the
            `Featurizer` object itself as a callable. This will ensure that potential
            validation can be run.

        Args:
            token (Token): Original token, without features

        Returns:
            Collection[Feature]: The token's features
        """
        return frozenset()
