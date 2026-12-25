"""Turns one or more texts into a single input.

Spec: specs/data/segments.md
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from caspr.core.requests import Input, PlacedToken
from caspr.core.tokens import Token


@dataclass(frozen=True, kw_only=True)
class Segment:
    """A text, and a token that says which part it plays, such as `segment:premise`."""

    token: Token
    text: str

    def __post_init__(self) -> None:
        """Refuse a segment without text."""
        if not self.text:
            msg = f"'{self.token}' has no text"
            raise ValueError(msg)


class InputBuilder(Protocol):
    """Says how the parts of an input are told apart."""

    def __call__(self, segments: Sequence[Segment], /) -> Input:
        """Turn the segments into one input."""


class SegmentInput:
    """Declares every segment, with a token that covers it."""

    def __call__(self, segments: Sequence[Segment], /) -> Input:
        """Place the characters one after another, and every segment on its own characters."""
        characters: list[PlacedToken] = []
        spans: list[PlacedToken] = []
        for segment in segments:
            start = len(characters)
            for position, character in enumerate(segment.text, start):
                token = Token(key="character", value=character)
                characters.append(PlacedToken(token=token, start=position, end=position + 1))
            spans.append(PlacedToken(token=segment.token, start=start, end=len(characters)))
        return Input(tokens=(*characters, *spans))


class LastSegmentInput:
    """Hides everything but the last segment, to see what can be answered without the first text."""

    def __call__(self, segments: Sequence[Segment], /) -> Input:
        """Build the input from the last segment only."""
        return SegmentInput()(segments[-1:])
