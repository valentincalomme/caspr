from typing import TYPE_CHECKING

from .base import CasprError

if TYPE_CHECKING:
    from collections.abc import Hashable


class MaximumSizeExceededError(CasprError):
    """Raise when adding an item to a vocabulary that has reached its maximum size."""

    def __init__(self, size: int, /) -> None:
        message = (
            "Attempted to add an item to a vocabulary that has already reached its"
            f" maximum size: {size=}"
        )
        super().__init__(message)


class ReindexingError(CasprError):
    """Raise when a vocabulary item is being reindexed."""

    def __init__(self, item: "Hashable", /) -> None:
        message = f"Attempted to reindex {item=}."
        super().__init__(message)


class InvalidVocabularyItemError(CasprError):
    """Raise when attempting to add an invalid item to a vocabulary."""

    def __init__(self, item: "Hashable", /) -> None:
        message = f"{item=} is an invalid vocabulary item."
        super().__init__(message)
