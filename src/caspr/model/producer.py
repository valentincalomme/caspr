"""Writes texts with a trained model: one character at a time, all at once, or in rounds.

Spec: specs/model/producer.md
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from heapq import nsmallest
from typing import Protocol

from caspr.core.requests import END, Blank, NewText, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.model.predictor import Prediction, Predictor

type Ask = Callable[[Sequence[Request]], Sequence[Prediction]]


class Producer(Protocol):
    """Decides which characters are asked for together, and what each of them sees. The same in training and in use."""

    @property
    def varies(self) -> bool:
        """Whether other random numbers give other blanks."""

    def blanks(self, length: int, /, *, rng: random.Random) -> Sequence[Blank]:
        """Return the places that are asked for in training. The text has this length, and then ends."""

    def fill(self, texts: Sequence[NewText], ask: Ask, /, *, at_most: int) -> list[str]:
        """Write every text. `ask` is a trained model, and no text gets longer than `at_most` characters."""


def write(predictor: Predictor, producer: Producer, texts: Sequence[NewText], *, at_most: int) -> list[str]:
    """Write all texts with a trained model, which reads every input once."""
    reading = predictor.read([text.input for text in texts])
    return producer.fill(texts, reading.predict_all, at_most=at_most)


@dataclass(frozen=True, kw_only=True)
class OneAtATime:
    """Every character sees all before it."""

    varies = False

    def blanks(self, length: int, /, *, rng: random.Random) -> Sequence[Blank]:  # noqa: ARG002, nothing is random
        """Ask for every character and for the end."""
        return [Blank(place, range(place)) for place in range(length + 1)]

    def fill(self, texts: Sequence[NewText], ask: Ask, /, *, at_most: int) -> list[str]:
        """Go on until every text has ended."""
        written: list[list[PlacedToken]] = [[] for _ in texts]
        unfinished = list(range(len(texts)))
        for place in range(at_most):
            given = ask([texts[number].ask(place, written[number]) for number in unfinished])
            chosen = [(number, one.answer) for number, one in zip(unfinished, given, strict=True)]
            unfinished = [number for number, token in chosen if not _is_end(token)]
            for number, token in chosen:
                written[number].append(texts[number].put(place, token))
            if not unfinished:
                break
        return [_text([placed.token for placed in own]) for own in written]


@dataclass(frozen=True, kw_only=True)
class AllAtOnce:
    """No character sees another one. `spare` says how many places after the end are asked for in training."""

    spare: int = 3
    varies = False

    def blanks(self, length: int, /, *, rng: random.Random) -> Sequence[Blank]:  # noqa: ARG002, nothing is random
        """Ask for every character, for the end, and for some places after it."""
        return [Blank(place, ()) for place in range(length + 1 + self.spare)]

    def fill(self, texts: Sequence[NewText], ask: Ask, /, *, at_most: int) -> list[str]:
        """Ask for all places, and keep what comes before the first end."""
        return [_text([one.answer for one in own]) for own in _first(texts, ask, at_most)]


@dataclass(frozen=True, kw_only=True)
class InRounds:
    """Starts all at once, and then asks for the least certain characters again, which see all others."""

    spare: int = 3
    rounds: int = 10
    varies = True

    def __post_init__(self) -> None:
        """Refuse to ask nothing."""
        if self.rounds < 1:
            msg = f"a text needs at least 1 round, got {self.rounds}"
            raise ValueError(msg)

    def blanks(self, length: int, /, *, rng: random.Random) -> Sequence[Blank]:
        """Ask for a random number of places, drawn from the text, its end, and some places after it."""
        places = range(length + 1 + self.spare)
        asked = set(rng.sample(places, k=rng.randint(1, len(places))))
        seen = [place for place in places if place not in asked]
        return [Blank(place, seen) for place in sorted(asked)]

    def fill(self, texts: Sequence[NewText], ask: Ask, /, *, at_most: int) -> list[str]:
        """Ask for fewer places in every round. The first round decides how many places a text has."""
        found = [_cut(own, self.spare) for own in _first(texts, ask, at_most)]
        for left in range(self.rounds - 1, 0, -1):
            requests: list[Request] = []
            asked: list[tuple[int, int]] = []
            for number, (text, own) in enumerate(zip(texts, found, strict=True)):
                gaps = [one.gap for one in own]
                again = nsmallest(max(1, len(own) * left // self.rounds), range(len(own)), key=gaps.__getitem__)
                others = [text.put(place, one.answer) for place, one in enumerate(own) if place not in again]
                requests += [text.ask(place, others) for place in again]
                asked += [(number, place) for place in again]
            for (number, place), one in zip(asked, ask(requests), strict=True):
                found[number][place] = one
        return [_text([one.answer for one in own]) for own in found]


def _first(texts: Sequence[NewText], ask: Ask, at_most: int) -> list[list[Prediction]]:
    """Ask for all places of every text at once."""
    given = ask([text.ask(place) for text in texts for place in range(at_most)])
    return [list(given[start : start + at_most]) for start in range(0, len(given), at_most)]


def _cut(found: list[Prediction], spare: int) -> list[Prediction]:
    """Keep the characters, the end and the places after it that are there in training as well."""
    ends = [place for place, one in enumerate(found) if _is_end(one.answer)]
    return found[: ends[0] + 1 + spare] if ends else found


def _is_end(token: Token) -> bool:
    return (token.key, token.value) == (END.key, END.value)  # it can have features


def _text(tokens: Sequence[Token]) -> str:
    """Read what comes before the first end."""
    ends = [place for place, token in enumerate(tokens) if _is_end(token)]
    return "".join(token.value for token in tokens[: ends[0] if ends else None])
