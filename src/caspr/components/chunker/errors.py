from collections.abc import Iterable

from caspr.errors import CasprError


class InvalidChunkingError(CasprError):
    """Raise when the chunks aren't as expected."""

    def __init__(self, text: str, chunks: Iterable[str]) -> None:
        message = "The text was chunked in an unexpected way."
        message += "-" * len(message) + "\n"
        message += f"Original:\n\t{text}\n"
        message += f"Chunks: {chunks}"
        super().__init__(message)


class ChunkingReconstructionError(CasprError):
    """Raise when chunks do not match the original string."""

    def __init__(self, text: str, chunks: Iterable[str]) -> None:
        message = "\nReconstructing the chunks does not yield the original string.\n"
        message += "-" * len(message) + "\n"
        message += f"Original:\n\t{text}\n"
        message += f"Reconstructed:\n\t{''.join(chunks)}\n"
        message += f"Chunks: {chunks}"
        super().__init__(message)
