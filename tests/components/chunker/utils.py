from collections.abc import Iterable

from caspr.components.chunker import Chunker


def validate_chunking(chunker: Chunker, text: str) -> Iterable[str]:
    """Validate that chunking yields tokens that can recreate the original text."""
    chunks = list(chunker.chunk(text))
    tokens = list(chunker(text))

    assert chunks == [token.value for token in tokens]
    assert len(chunks) == len(tokens)
    assert "".join(substring for substring in chunks) == text

    return chunks
