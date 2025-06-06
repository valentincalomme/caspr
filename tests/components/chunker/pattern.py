import random

import hypothesis.strategies as st
from hypothesis import given

from caspr.components.chunker import RandomChunker


class PatternChunkerTests:
    """Tests specific to the pattern chunker."""

    @staticmethod
    @given(text=st.text())
    def idempotence_tests(text: str) -> None:
        """Checks that a random chunker is indeed idempotent if the seed is reset."""
        chunker = RandomChunker(max_length=random.randint(1, max(1, len(text))))
        chunker.seed(text)
        chunks = list(chunker(text))
        chunker.seed(text)

        if list(chunker(text)) != chunks:
            msg = "Different chunks are produced from the same string."
            raise ValueError(msg)
