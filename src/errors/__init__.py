"""CASPr specific errors.

It is highly recommended to throw custom errors within the codebase as it makes it
easier to test that it is indeed CASPr that throws the error, not an underlying process.
"""

from .vocabulary import MaximumSizeExceededError, ReindexingError

__all__ = ["MaximumSizeExceededError", "ReindexingError"]
