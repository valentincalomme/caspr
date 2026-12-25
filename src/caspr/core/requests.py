"""What the model gets: an input, a task placed on it, and the candidates.

Spec: specs/core/requests.md
"""

from collections.abc import Iterator
from dataclasses import dataclass

from caspr.core.tokens import Token


@dataclass(frozen=True, kw_only=True)
class PlacedToken:
    """A token that covers a stretch of text. The end is exclusive."""

    token: Token
    start: int
    end: int

    def __post_init__(self) -> None:
        """Refuse a stretch that is empty or starts before the text."""
        if not 0 <= self.start < self.end:
            msg = f"'{self.token}' can't be placed from {self.start} to {self.end}"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class Input:
    """Everything the encoder reads: characters, and what is said about stretches of them."""

    tokens: tuple[PlacedToken, ...]

    def __post_init__(self) -> None:
        """Refuse an input without tokens."""
        if not self.tokens:
            msg = "an input needs at least one token"
            raise ValueError(msg)

    @property
    def length(self) -> int:
        """Where the last stretch of text ends."""
        return max(placed.end for placed in self.tokens)


@dataclass(frozen=True, kw_only=True)
class Request:
    """A task placed on an input, with the candidates to choose from."""

    input: Input
    task: PlacedToken
    candidates: tuple[Token, ...]

    def __post_init__(self) -> None:
        """Refuse candidates that leave nothing to choose."""
        different = len(set(self.candidates))
        if different <= 1 or different < len(self.candidates):
            msg = f"a request needs at least two different candidates, got {[str(c) for c in self.candidates]}"
            raise ValueError(msg)

    def tokens(self) -> Iterator[Token]:
        """Every token in the input, the task and the candidates."""
        yield from (placed.token for placed in self.input.tokens)
        yield self.task.token
        yield from self.candidates


@dataclass(frozen=True, kw_only=True)
class Example:
    """A request with its right answer."""

    request: Request
    answer: Token

    def __post_init__(self) -> None:
        """Refuse an answer that can't be chosen."""
        if self.answer not in self.request.candidates:
            msg = f"the answer '{self.answer}' is not one of the candidates"
            raise ValueError(msg)
