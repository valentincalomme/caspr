import pytest

from caspr.components.chunker import (
    CharacterChunker,
    Chunker,
    PreTrainedChunker,
    RandomChunker,
    WindowChunker,
    WordChunker,
)


@pytest.mark.parametrize(
    "chunker",
    [
        CharacterChunker(),
        WordChunker(),
        WindowChunker(window_size=2),
        WindowChunker(window_size=2, offset=1),
        RandomChunker(max_length=2),
        RandomChunker(max_length=1),
        PreTrainedChunker("gpt2"),
    ],
    ids=str,
)
class ChunkerTests:  # noqa: D101
    @pytest.mark.parametrize(
        "text", ["Hello world!", pytest.param("", id="Empty string")]
    )
    @staticmethod
    def test_happy_path(chunker: Chunker, text: str) -> None:  # noqa: D102
        Chunker.validate(text, chunker(text))
