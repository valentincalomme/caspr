"""Module containing various implementations of Chunker objects.

There are 3 main types of chunkers:

- Word-based
- Character-based
- Subword-based (i.e. BPE)
"""

from .base import Chunker
from .character import CharacterChunker
from .pattern import PatternChunker
from .pre_trained import PreTrainedChunker
from .random import RandomChunker
from .window import WindowChunker
from .word import WordChunker

__all__ = [
    "CharacterChunker",
    "Chunker",
    "PatternChunker",
    "PreTrainedChunker",
    "RandomChunker",
    "WindowChunker",
    "WordChunker",
]
