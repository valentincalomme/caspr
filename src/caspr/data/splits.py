"""Divides examples over training, development and test, without sharing a text.

Spec: specs/data/splits.md
"""

import random
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

type Split = Literal["train", "dev", "test"]


@dataclass(frozen=True, kw_only=True)
class SplitPlan:
    """Which percentage of the data goes where. Stratified by a field, every label of it keeps its share."""

    train: int
    dev: int
    test: int
    seed: int
    stratified_by: str | None = None  # None: random, and the labels are left to chance

    def __post_init__(self) -> None:
        """Refuse percentages that leave something over, and a run without anything to train or test on."""
        together = self.train + self.dev + self.test
        if together != 100:  # noqa: PLR2004, percent
            msg = f"train, dev and test have to be 100 percent together, got {together}"
            raise ValueError(msg)
        if self.train < 1 or self.dev < 0 or self.test < 1:
            msg = "train and test need at least 1 percent, and dev can't be below 0"
            raise ValueError(msg)


def split_by_text(texts: Sequence[Collection[str]], labels: Sequence[str], plan: SplitPlan) -> list[Split]:
    """Return the split of every example, given all texts that belong to it. Labels only count if stratified."""
    if plan.stratified_by is None:
        labels = [""] * len(labels)  # one label for all, so there is nothing to keep even
    others = sorted(_connected(texts), key=len)[:-1]
    random.Random(f"split {plan.seed}").shuffle(others)  # noqa: S311, this is not about secrets
    if plan.stratified_by is not None:
        others.sort(key=len, reverse=True)  # the small ones fill what is left between the large ones
    splits: list[Split] = ["train"] * len(texts)  # the largest group stays there
    shares: Mapping[Split, int] = {"test": plan.test, "dev": plan.dev}
    total = Counter(labels)
    room = {split: {label: count * share // 100 for label, count in total.items()} for split, share in shares.items()}
    for group in others:
        own = Counter(labels[example] for example in group)
        chosen = next(
            (split for split, left in room.items() if all(count <= left[label] for label, count in own.items())), None
        )
        if chosen is not None:
            for example in group:
                splits[example] = chosen
                room[chosen][labels[example]] -= 1
    return splits


def draw(labels: Sequence[str], count: int, *, seed: str, part: int = 0) -> list[int]:
    """Return the places of some records, every label in about its share. A smaller count gives a part of a larger.

    All records stand in one order, and every part starts somewhere else in it: part 0 at the beginning, 1 at a half, 2
    and 3 at a quarter and three quarters, and so on. So two parts don't overlap up to half of the records, four parts
    up to a quarter, and nobody has to say beforehand how many parts there will be.
    """
    if count > len(labels):
        msg = f"{count} records are asked for, and there are only {len(labels)}"
        raise ValueError(msg)
    order = random.Random(f"records {seed}").sample(range(len(labels)), k=len(labels))  # noqa: S311, not about secrets
    total = Counter(labels)
    seen: Counter[str] = Counter()
    places = {}
    for example in order:
        label = labels[example]
        places[example] = (seen[label] + 0.5) / total[label]
        seen[label] += 1
    even = sorted(order, key=places.__getitem__)
    bits = f"{abs(part):b}"
    start = int(bits[::-1], 2) * len(even) // 2 ** len(bits)
    return sorted((even[start:] + even[:start])[:count])


def split_by_name(name: str) -> Split:
    """Put about a tenth of all names in test and a tenth in development. A name is always in the same split."""
    place = random.Random(f"split of {name}").random()  # noqa: S311, this is not about secrets
    return "test" if place < 1 / 10 else "dev" if place < 2 / 10 else "train"


def _connected(texts: Sequence[Collection[str]]) -> list[list[int]]:
    """Put examples together that share a text, directly or through other examples."""
    with_text: dict[str, list[int]] = {}
    for example, own in enumerate(texts):
        for text in own:
            with_text.setdefault(text, []).append(example)
    groups = []
    seen: set[int] = set()
    for first in range(len(texts)):
        if first in seen:
            continue
        seen.add(first)
        group = [first]
        for example in group:  # grows while it is read
            for other in (other for text in texts[example] for other in with_text[text]):
                if other not in seen:
                    seen.add(other)
                    group.append(other)
        groups.append(group)
    return groups
