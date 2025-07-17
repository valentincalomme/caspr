from collections.abc import Iterable
from typing import final, override

from caspr.components.chunker.base import Chunker
from caspr.components.chunker.character import CharacterChunker
from caspr.components.featurizer.base import Featurizer
from caspr.components.featurizer.simple import SimpleFeaturizer
from caspr.components.tokenizer.base import Tokenizer
from caspr.token import Token


class SimpleTokenizer(Tokenizer):
    """A simple tokenizer uses a chunker and a featurizer to generate tokens."""

    __slots__ = ("__chunker", "__featurizer")

    def __init__(
        self, chunker: Chunker | None = None, featurizer: Featurizer | None = None
    ) -> None:
        """By default, a character chunker and a simple featurizer is used."""
        self.__chunker = chunker or CharacterChunker()
        self.__featurizer = featurizer or SimpleFeaturizer()

    @final
    @override
    def tokenize(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens."""
        yield from (self.__featurizer(chunk) for chunk in self.__chunker(text))
