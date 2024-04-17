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
    """Raise when the item of a vocabulary item is being reindexed."""

    def __init__(self, item: "Hashable") -> None:
        message = f"Attempted to reindex {item=} that already exists in the vocabulary."
        super().__init__(message)
        super().__init__(message)
