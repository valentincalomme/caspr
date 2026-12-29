"""Lets a sampler decide what a model trains on, and shows it the answers it asks for.

Spec: specs/data/mix.md
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict

from caspr.data.samplers import Rounds, Sampler, SamplerState, TaskExamples


class MixedTasks:
    """Several tasks in one list of examples, one task after the other.

    A sampler knows an example by its task and number, and training by its position in the list.
    """

    def __init__(
        self, *, tasks: Sequence[TaskExamples], lengths: Sequence[int], sampler: Sampler, rounds: Rounds
    ) -> None:
        """Take the length of every example in the list. The sampler has the same tasks and rounds."""
        if sum(task.count for task in tasks) != len(lengths):
            msg = f"the tasks have {sum(task.count for task in tasks)} examples, and the list has {len(lengths)}"
            raise ValueError(msg)
        self.steps = rounds.steps
        self._sampler = sampler
        self._starts: dict[str, int] = {}
        self._watched: dict[str, list[int]] = {}
        start = 0
        for task in tasks:
            self._starts[task.name] = start
            self._watched[task.name] = [start + number for number in task.watch(seed=rounds.seed)]
            start += task.count
        watched = set(self.watched)
        training = sorted((position for position in range(start) if position not in watched), key=lengths.__getitem__)
        size = rounds.batch_size
        self._everything = [training[first : first + size] for first in range(0, len(training), size)]

    @property
    def watched(self) -> list[int]:
        """The examples that are not trained on, in the order in which `observe` wants the answers."""
        return [position for own in self._watched.values() for position in own]

    def plan(self, number: int, /) -> list[list[int]]:
        """Return the batches of this round, as positions in the list. Every call moves on to the next examples."""
        return [[self._starts[draw.task] + draw.example for draw in step] for step in self._sampler.plan(number).steps]

    def everything(self) -> list[list[int]]:
        """Return all training examples once, those of similar length together."""
        return self._everything

    def observe(self, answers: Sequence[str], /) -> None:
        """Hand the answers on the watched examples to the sampler, per task."""
        given = dict(zip(self.watched, answers, strict=True))
        self._sampler.observe({name: [given[position] for position in own] for name, own in self._watched.items()})

    def state(self) -> dict[str, object]:
        """Return what the sampler remembers, as plain values that can be saved."""
        return asdict(self._sampler.state())

    def restore(self, state: Mapping[str, object], /) -> None:
        """Continue from there."""
        self._sampler.restore(SamplerState(**state))  # ty: ignore[invalid-argument-type]  # made by the function above
