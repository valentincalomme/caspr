"""Turns items into examples. An example has the same form for every task: an input, a task on it, and an answer.

Spec: specs/data/tasks.md
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from caspr.core.requests import Example, Input, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.data.items import Item
from caspr.data.segments import InputBuilder, Segment

YES, NO = Token(answer="yes"), Token(answer="no")
END = Token(boundary="end")  # the answer when a text is complete


type Answer = Callable[[Sequence[Request]], Sequence[Token]]


class Task(Protocol):
    """Asks something about items."""

    def examples(self, items: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Make no, one or many examples of every item. All items are of the same split."""


@dataclass(frozen=True, kw_only=True)
class AskLabel:
    """Supervised: what is the label? Asked about all of the text or a part, wherever the label is."""

    task: Token
    field: str
    candidates: tuple[Token, ...]
    build: InputBuilder

    def examples(self, items: Sequence[Item], /, *, rng: random.Random) -> list[Example]:  # noqa: ARG002, no chance
        """Make one example per label."""
        made = []
        for item in items:
            text = self.build(item.segments)
            for label in item.about(self.field):
                end = text.length if label.end is None else label.end
                made.append(ask(text, self.task, label.start, end, self.candidates, label.value))
        return made


@dataclass(frozen=True, kw_only=True)
class Produce:
    """Supervised: write a text, one character at a time. The task stands where the next character will come."""

    task: Token
    source: Token  # the segments that are given and that have to be produced
    target: Token
    characters: tuple[Token, ...]
    build: InputBuilder

    def examples(self, items: Sequence[Item], /, *, rng: random.Random) -> list[Example]:  # noqa: ARG002, no chance
        """Make one example per character, which sees the right characters before it, and one for the end."""
        made = []
        for item in items:
            texts = {segment.token: segment.text for segment in item.segments}
            source, target = texts[self.source], texts[self.target]
            answers = [*(Token(character=character) for character in target), END]
            made += [
                Example(request=self.request(source, target[:place]), answer=answer)
                for place, answer in enumerate(answers)
            ]
        return made

    def request(self, source: str, so_far: str) -> Request:
        """Ask for the next character."""
        segments = [Segment(token=self.source, text=source)]
        if so_far:
            segments.append(Segment(token=self.target, text=so_far))
        text = self.build(segments)
        placed = PlacedToken(token=self.task, start=text.length, end=text.length + 1)
        return Request(input=text, task=placed, candidates=(*self.characters, END))

    def write(self, sources: Sequence[str], *, answer: Answer, at_most: int) -> list[str]:
        """Produce a text for every source. `answer` is a trained model. It stops at `at_most` characters."""
        written = [""] * len(sources)
        unfinished = list(range(len(sources)))
        for _ in range(at_most):
            given = answer([self.request(sources[place], written[place]) for place in unfinished])
            going_on = [(place, token) for place, token in zip(unfinished, given, strict=True) if token != END]
            for place, token in going_on:
                written[place] += token.value
            unfinished = [place for place, _ in going_on]
            if not unfinished:
                break
        return written


def ask(  # noqa: PLR0913, PLR0917, everything that an example consists of
    text: Input, task: Token, start: int, end: int, candidates: tuple[Token, ...], answer: Token
) -> Example:
    """Place a task on a stretch of text."""
    request = Request(input=text, task=PlacedToken(token=task, start=start, end=end), candidates=candidates)
    return Example(request=request, answer=answer)
