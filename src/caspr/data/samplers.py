"""Decides which tasks fill the batches of the next round.

Spec: specs/data/samplers.md
"""

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol


@dataclass(frozen=True, kw_only=True)
class TaskExamples:
    """The examples of one task, known by their number. Some are only watched, and never trained on."""

    name: str
    count: int
    watched: int = 0

    def __post_init__(self) -> None:
        """Refuse a task without anything to train on."""
        if not 0 <= self.watched < self.count:
            msg = f"'{self.name}' has {self.count} examples, so {self.watched} can't be watched"
            raise ValueError(msg)

    @property
    def training(self) -> int:
        """How many examples are left to train on."""
        return self.count - self.watched

    def watch(self, *, seed: int) -> tuple[int, ...]:
        """Return the examples to watch: a fixed choice for this seed."""
        return _shuffled(f"{seed}/{self.name}", self.count)[: self.watched]

    def draw(self, number: int, *, seed: int) -> int:
        """Return the example that comes up at this draw, counted from 0. Each time around has its own order."""
        around, place = divmod(number, self.training)
        unwatched = self.watched + _shuffled(f"{seed}/{self.name}/{around}", self.training)[place]
        return _shuffled(f"{seed}/{self.name}", self.count)[unwatched]


@dataclass(frozen=True, kw_only=True)
class Draw:
    """One place in a batch: an example of a task."""

    task: str
    example: int


@dataclass(frozen=True, kw_only=True)
class Plan:
    """What every step of a round trains on, and the shares that led to it."""

    shares: Mapping[str, float]
    steps: tuple[tuple[Draw, ...], ...]


@dataclass(frozen=True, kw_only=True)
class SamplerState:
    """All that a sampler has to remember between rounds."""

    drawn: Mapping[str, int]
    changing: Mapping[str, float] = field(default_factory=dict)
    answers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Rounds:
    """How long a round is, and the seed of the run."""

    seed: int
    steps: int
    batch_size: int


class Sampler(Protocol):
    """Decides which tasks fill the batches of the next round."""

    def plan(self, round_number: int, /) -> Plan:
        """Plan the next round. Every call moves on to the next examples."""

    def observe(self, answers: Mapping[str, Sequence[str]], /) -> None:
        """Take the answers on the watched examples of each task, always in the same order."""

    def state(self) -> SamplerState:
        """Return what is needed to continue later."""

    def restore(self, state: SamplerState, /) -> None:
        """Continue from there."""


class _FixedSampler:
    """Shares that never change."""

    def __init__(self, *, tasks: Sequence[TaskExamples], rounds: Rounds, shares: Mapping[str, float]) -> None:
        self._draws = _Draws(tasks=tasks, rounds=rounds)
        self._shares = shares

    def plan(self, round_number: int, /) -> Plan:
        """Plan with the same shares in every round."""
        return self._draws.plan(round_number, self._shares)

    def observe(self, _: Mapping[str, Sequence[str]], /) -> None:
        """Do nothing: the answers play no part."""

    def state(self) -> SamplerState:
        """Return how many examples were drawn."""
        return SamplerState(drawn=dict(self._draws.drawn))

    def restore(self, state: SamplerState, /) -> None:
        """Continue with the next examples."""
        self._draws.drawn = dict(state.drawn)


class UniformSampler(_FixedSampler):
    """Every task equally often."""

    def __init__(self, *, tasks: Sequence[TaskExamples], rounds: Rounds) -> None:
        """Divide the places over the tasks."""
        super().__init__(tasks=tasks, rounds=rounds, shares={task.name: 1 / len(tasks) for task in tasks})


class SizeSampler(_FixedSampler):
    """Large tasks more often than small ones. With an exponent of 1 every example is drawn equally often."""

    def __init__(self, *, tasks: Sequence[TaskExamples], rounds: Rounds, exponent: float = 1.0) -> None:
        """Take a lower exponent to follow the sizes less. With 0, every task gets the same share."""
        super().__init__(
            tasks=tasks, rounds=rounds, shares=_shares({task.name: task.training**exponent for task in tasks})
        )


class GivenSampler(_FixedSampler):
    """Every task as often as it is told."""

    def __init__(self, *, tasks: Sequence[TaskExamples], rounds: Rounds, weights: Mapping[str, float]) -> None:
        """Take one weight per task. Only how they compare matters."""
        names = {task.name for task in tasks}
        if set(weights) != names or min(weights.values(), default=0) <= 0:
            msg = f"every task needs a weight above 0, and the tasks are {sorted(names)}, got {dict(weights)}"
            raise ValueError(msg)
        super().__init__(tasks=tasks, rounds=rounds, shares=_shares(weights))


class AdaptiveSampler:
    """Tasks whose answers still change are drawn more often."""

    def __init__(self, *, tasks: Sequence[TaskExamples], rounds: Rounds, minimum_share: float) -> None:
        """Only follow tasks with watched examples. The minimum is a part of an equal share."""
        if not 0 < minimum_share <= 1:
            msg = f"the minimum is a part of an equal share, above 0 and at most 1, got {minimum_share}"
            raise ValueError(msg)
        self._draws = _Draws(tasks=tasks, rounds=rounds)
        self._minimum = minimum_share / len(tasks)
        self._changing = {task.name: 1.0 for task in tasks if task.watched}
        self._answers: dict[str, tuple[str, ...]] = {}

    def plan(self, round_number: int, /) -> Plan:
        """Plan with the shares that follow from the last look."""
        return self._draws.plan(round_number, self._shares())

    def observe(self, answers: Mapping[str, Sequence[str]], /) -> None:
        """Count how many answers changed since the last look. Half of the result is history."""
        for name in self._changing:
            new, old = tuple(answers[name]), self._answers.get(name)
            if old is not None:
                changed = sum(a != b for a, b in zip(old, new, strict=True)) / len(new)
                self._changing[name] = (self._changing[name] + changed) / 2
            self._answers[name] = new

    def state(self) -> SamplerState:
        """Return the draws, the history and the last answers."""
        return SamplerState(drawn=dict(self._draws.drawn), changing=dict(self._changing), answers=dict(self._answers))

    def restore(self, state: SamplerState, /) -> None:
        """Continue as if nothing happened."""
        self._draws.drawn = dict(state.drawn)
        self._changing, self._answers = dict(state.changing), dict(state.answers)

    def _shares(self) -> dict[str, float]:
        """Give everyone the minimum, and divide the rest over the watched tasks by how much they change."""
        names = list(self._draws.drawn)
        # The tiny number keeps the shares equal when nothing changes any more, as in the design check
        weights = {name: change + 1e-6 for name, change in self._changing.items()} or dict.fromkeys(names, 1.0)
        rest, total = 1 - self._minimum * len(names), sum(weights.values())
        return {name: self._minimum + rest * weights.get(name, 0.0) / total for name in names}


class _Draws:
    """Turns shares into a plan, and remembers how far every task is."""

    def __init__(self, *, tasks: Sequence[TaskExamples], rounds: Rounds) -> None:
        self._tasks = {task.name: task for task in tasks}
        self._rounds = rounds
        self.drawn = dict.fromkeys(self._tasks, 0)
        if not tasks or len(self._tasks) < len(tasks):
            msg = f"a sampler needs tasks with different names, got {[task.name for task in tasks]}"
            raise ValueError(msg)

    def plan(self, round_number: int, shares: Mapping[str, float]) -> Plan:
        """Fill the places of a round, in an order that belongs to this round."""
        rounds = self._rounds
        order = random.Random(f"{rounds.seed}/round/{round_number}")  # noqa: S311, this is not about security
        names = _fill(shares, places=rounds.steps * rounds.batch_size, offset=order.random())
        order.shuffle(names)
        draws = [self._next(name) for name in names]
        size = rounds.batch_size
        return Plan(shares=shares, steps=tuple(tuple(draws[i : i + size]) for i in range(0, len(draws), size)))

    def _next(self, name: str) -> Draw:
        number = self.drawn[name]
        self.drawn[name] += 1
        return Draw(task=name, example=self._tasks[name].draw(number, seed=self._rounds.seed))


def _shares(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    return {name: weight / total for name, weight in weights.items()}


def _fill(shares: Mapping[str, float], *, places: int, offset: float) -> list[str]:
    """Repeat every task as often as its share says. The random offset rounds a small share up now and then."""
    names: list[str] = []
    until = 0.0
    for name, share in shares.items():
        until += share * places
        names += [name] * (math.floor(round(until, 6) + offset) - len(names))
    return names


@lru_cache(maxsize=256)
def _shuffled(seed: str, count: int) -> tuple[int, ...]:
    """Shuffle the numbers below this count. Kept, because every draw asks for it again."""
    numbers = list(range(count))
    random.Random(seed).shuffle(numbers)  # noqa: S311, this is not about security
    return tuple(numbers)
