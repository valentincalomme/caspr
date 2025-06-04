"""Module containing various implementations of Chunker objects.

There are 3 main types of chunkers:

- Word-based
- Character-based
- Subword-based (i.e. BPE)
"""

from caspr.components.chunker.base import Chunker
from caspr.components.chunker.character import CharacterChunker
from caspr.components.chunker.pattern import PatternChunker
from caspr.components.chunker.pre_trained import PreTrainedChunker
from caspr.components.chunker.random_chunker import RandomChunker
from caspr.components.chunker.window import WindowChunker
from caspr.components.chunker.word import WordChunker

__all__ = [
    "CharacterChunker",
    "Chunker",
    "PatternChunker",
    "PreTrainedChunker",
    "RandomChunker",
    "WindowChunker",
    "WordChunker",
]
