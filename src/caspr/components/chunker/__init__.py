"""Module containing various implementations of the Chunker protocol.

There are 3 main types of chunkers:
- Word-based
- Character-based
- Subword-based
"""

from .abc import Chunker
from .character import CharacterChunker
from .word import WordChunker

__all__ = [
    "CharacterChunker",
    "WordChunker",
    "Chunker",
]
