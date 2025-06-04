from collections.abc import Iterable

from caspr.errors import CasprError


class ChunkingError(CasprError):
    """Raise when an exception happens during chunking."""

    def __init__(self, text: str, chunks: Iterable[str]) -> None:
        message = "\nReconstructing the chunks does not yield the original string.\n"
        message += "-" * len(message) + "\n"
        message += f"Original:\n\t{text}\n"
        message += f"Reconstructed:\n\t{''.join(chunks)}\n"
        message += f"Chunks: {chunks}"
        super().__init__(message)
