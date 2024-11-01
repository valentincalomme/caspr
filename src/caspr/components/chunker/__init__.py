"""Module containing various implementations of the Chunker protocol.

There are 3 main types of chunkers:

- Word-based
- Character-based
- Subword-based
"""

from .base import Chunker
from .character import CharacterChunker
from .subword import SubwordChunker
from .word import WordChunker

__all__ = [
    "CharacterChunker",
    "Chunker",
    "SubwordChunker",
    "WordChunker",
]
