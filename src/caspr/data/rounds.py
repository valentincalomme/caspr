"""Divides examples over batches, differently in every round.

Spec: specs/data/rounds.md
"""

import random
from collections.abc import Sequence

CHUNK = 20  # batches that are sorted by length together, as in the pilot


class RoundsByLength:
    """Shuffles, and then puts examples of similar length together."""

    def __init__(self, lengths: Sequence[int], *, batch_size: int, seed: int) -> None:
        """Take the length of every example."""
        self._lengths = tuple(lengths)
        self._batch_size = batch_size
        self._seed = seed

    def __call__(self, number: int, /) -> list[list[int]]:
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
