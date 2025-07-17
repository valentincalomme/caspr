from collections.abc import Mapping
from typing import override

from caspr.components.featurizer.base import Featurizer
from caspr.token import Token


class SimpleFeaturizer(Featurizer):
    """Returns feature-free tokens when no predefined value is found."""

    def __init__(self, mapping: Mapping[str, Token] | None = None) -> None:
        super().__init__()
        self.__mapping = mapping or {}

    @override
    def featurize(self, text: str) -> Token:
        """Returns feature-free tokens when no predefined value is found."""
        if text not in self.__mapping:
            return Token(key="SPAN", value=text)
        return self.__mapping[text]
