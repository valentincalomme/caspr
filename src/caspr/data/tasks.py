"""Turns items into examples. An example has the same form for every task: an input, a task on it, and an answer.

Spec: specs/data/tasks.md
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import ClassVar, Protocol

from caspr.core.requests import Example, Input, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.data.items import Item
from caspr.data.segments import InputBuilder, Segment

YES, NO = Token(answer="yes"), Token(answer="no")
END = Token(boundary="end")  # the answer when a text is complete


type Answer = Callable[[Sequence[Request]], Sequence[Token]]


class Task(Protocol):
    """Asks something about items."""

    @property
    def varies(self) -> bool:
        """Whether other random numbers give other examples."""

    def usable(self, items: Sequence[Item], /) -> list[Item]:
        """Return what can be asked about. That may be a part of an item, such as one of its texts."""

    def examples(self, item: Item, others: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Make the examples of one usable item, always the same number. The others are all usable ones of its split."""


def make_examples(task: Task, items: Sequence[Item], *, seed: str) -> list[Example]:
    """Make all examples of these items, which have to be of one split."""
    usable = task.usable(items)
    return [
        example for number, item in enumerate(usable) for example in task.examples(item, usable, rng=_rng(seed, number))
    ]


class RenewedExamples:
    """Other examples in every round, for a task that varies. An example of a round is only made when it is needed.

    The position of an example says which item it is about, in every round.
    """

    def __init__(self, task: Task, items: Sequence[Item], *, seed: str) -> None:
        """Take the items of one split."""
        self._task = task
        self._usable = task.usable(items)
        self._seed = seed
        first = [task.examples(item, self._usable, rng=_rng(seed, number)) for number, item in enumerate(self._usable)]
        self._places = [(number, place) for number, made in enumerate(first) for place in range(len(made))]

    def __len__(self) -> int:
        """Return how many examples there are, which is the same in every round."""
        return len(self._places)

    def in_round(self, number: int) -> Callable[[int], Example]:
        """Return what gives the example at a position. The first round, 0, has those of `make_examples`."""
        seed = self._seed if number == 0 else f"{self._seed}, round {number}"

        @cache
        def about(item: int) -> list[Example]:
            return self._task.examples(self._usable[item], self._usable, rng=_rng(seed, item))

        def example(position: int) -> Example:
            item, place = self._places[position]
            return about(item)[place]

        return example


def _rng(seed: str, number: int) -> random.Random:
    return random.Random(f"{seed}, item {number}")  # noqa: S311, this is not about secrets


@dataclass(frozen=True, kw_only=True)
class AskLabel:
    """Supervised: what is the label? Asked about all of the text or a part, wherever the label is."""

    task: Token
    field: str
    candidates: tuple[Token, ...]
    build: InputBuilder

    varies: ClassVar[bool] = False

    def usable(self, items: Sequence[Item], /) -> list[Item]:
        """Return the items with a label in this field."""
        return [item for item in items if item.about(self.field)]

    def examples(self, item: Item, _: Sequence[Item], /, *, rng: random.Random) -> list[Example]:  # noqa: ARG002
        """Make one example per label."""
        text = self.build(item.segments)
        return [
            ask(
                text,
                self.task,
                label.start,
                text.length if label.end is None else label.end,
                self.candidates,
                label.value,
            )
            for label in item.about(self.field)
        ]


@dataclass(frozen=True, kw_only=True)
class Produce:
    """Supervised: write a text, one character at a time. The task stands where the next character will come."""

    task: Token
    source: Token  # the segments that are given and that have to be produced
    target: Token
    characters: tuple[Token, ...]
    build: InputBuilder

    varies: ClassVar[bool] = False

    def usable(self, items: Sequence[Item], /) -> list[Item]:
        """Return the items that have both segments."""
        return [item for item in items if {self.source, self.target} <= {segment.token for segment in item.segments}]

    def examples(self, item: Item, _: Sequence[Item], /, *, rng: random.Random) -> list[Example]:  # noqa: ARG002
        """Make one example per character, which sees the right characters before it, and one for the end."""
        texts = {segment.token: segment.text for segment in item.segments}
        source, target = texts[self.source], texts[self.target]
        answers = [*(Token(character=character) for character in target), END]
        return [
            Example(request=self.request(source, target[:place]), answer=answer) for place, answer in enumerate(answers)
        ]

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
