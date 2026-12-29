"""Turns one or more texts into a single input.

Spec: specs/data/segments.md
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from caspr.core.requests import Input, PlacedToken
from caspr.core.tokens import Token
from caspr.data.records import Placeholder

HIDDEN = Token(placeholder="character")
SPAN = Token(segment="word")  # covers a word, or stands in the place of one


@dataclass(frozen=True, kw_only=True)
class Shown:
    """A text as the model sees it, and a token that says which part it plays, such as `segment:premise`.

    At the hidden positions, `placeholder:character` takes the place of what is there. The text has no characters where
    `placeholders` are.
    """

    token: Token
    text: str
    hidden: frozenset[int] = frozenset()
    placeholders: tuple[Placeholder, ...] = ()

    def __post_init__(self) -> None:
        """Refuse a segment without text."""
        if not self.text:
            msg = f"'{self.token}' has no text"
            raise ValueError(msg)


class InputBuilder(Protocol):
    """Says what an input consists of."""

    def __call__(self, segments: Sequence[Shown], /) -> Input:
        """Turn the segments into one input."""


class SegmentInput:
    """Gives every segment its own positions, and a token that covers it."""

    def __call__(self, segments: Sequence[Shown], /) -> Input:
        """Place the characters first, then the placeholders, and then every segment on all that is in it."""
        empty = [{place for one in segment.placeholders for place in range(one.start, one.end)} for segment in segments]
        characters = [
            PlacedToken(
                token=HIDDEN if place in segment.hidden else Token(character=character),
                segment=number,
                start=place,
                end=place + 1,
            )
            for number, segment in enumerate(segments)
            for place, character in enumerate(segment.text)
            if place not in empty[number]
        ]
        placeholders = [
            PlacedToken(token=one.token, segment=number, start=one.start, end=one.end)
            for number, segment in enumerate(segments)
            for one in segment.placeholders
        ]
        spans = [
            PlacedToken(token=segment.token, segment=number, start=0, end=len(segment.text))
            for number, segment in enumerate(segments)
        ]
        return Input(tokens=(*characters, *placeholders, *spans))


class LastSegmentInput:
    """Hides everything but the last segment, to see what can be answered without the first text."""

    def __call__(self, segments: Sequence[Shown], /) -> Input:
        """Build the input from the last segment only."""
        return SegmentInput()(segments[-1:])
