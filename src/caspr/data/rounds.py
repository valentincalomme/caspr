"""Divides examples over batches, differently in every round.

Spec: specs/data/rounds.md
"""

import math
import random
from collections.abc import Mapping, Sequence

CHUNK = 20  # batches that are sorted by length together


class RoundsByLength:
    """Every example once per round. Shuffles, and then puts examples of similar length together."""

    watched: Sequence[int] = ()  # nothing is kept apart

    def __init__(self, lengths: Sequence[int], *, batch_size: int, seed: int) -> None:
        """Take the length of every example."""
        self._lengths = tuple(lengths)
        self._batch_size = batch_size
        self._seed = seed
        self.steps = math.ceil(len(self._lengths) / batch_size)

    def plan(self, number: int, /) -> list[list[int]]:
        """Return the batches of this round, as positions in the list of examples."""
        rng = random.Random(f"{self._seed}, round {number}")  # noqa: S311, this is not about secrets
        order = rng.sample(range(len(self._lengths)), k=len(self._lengths))
        size = self._batch_size
        batches = []
        for start in range(0, len(order), size * CHUNK):
            chunk = sorted(order[start : start + size * CHUNK], key=self._lengths.__getitem__)
            batches += [chunk[first : first + size] for first in range(0, len(chunk), size)]
        rng.shuffle(batches)
        return batches

    def everything(self) -> list[list[int]]:
        """Return all examples once."""
        return self.plan(0)

    def observe(self, _: Sequence[str], /) -> None:
        """Do nothing: no answers are asked for."""

    def state(self) -> dict[str, object]:
        """Return nothing, because a round only depends on its number."""
        return {}

    def restore(self, _: Mapping[str, object], /) -> None:
        """Do nothing."""
