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
    """How many items are taken, and which percentage of them goes where.

    A stratified draw keeps the share of every label the same, a random one leaves that to chance.
    """

    kind: Literal["random", "stratified"]
    items: int | Literal["all"]
    train: int
    dev: int
    test: int
    seed: int

    def __post_init__(self) -> None:
        """Refuse percentages that leave something over, and a run without anything to train or test on."""
        together = self.train + self.dev + self.test
        if together != 100:  # noqa: PLR2004, percent
            msg = f"train, dev and test have to be 100 percent together, got {together}"
            raise ValueError(msg)
        if self.train < 1 or self.dev < 0 or self.test < 1:
            msg = "train and test need at least 1 percent, and dev can't be below 0"
            raise ValueError(msg)
        if self.items != "all" and self.items < 1:
            msg = f"items has to be at least 1, got {self.items}"
            raise ValueError(msg)


def split_by_text(texts: Sequence[Collection[str]], labels: Sequence[str], plan: SplitPlan) -> list[Split | None]:
    """Return the split of every example, given all texts that belong to it. None: it is not taken."""
    if plan.kind == "random":
        labels = [""] * len(labels)  # one label for all, so there is nothing to keep even
    taken = _draw(labels, plan)
    *others, largest = sorted(_connected([texts[example] for example in taken]), key=len)
    random.Random(f"split {plan.seed}").shuffle(others)  # noqa: S311, this is not about secrets
    if plan.kind == "stratified":
        others.sort(key=len, reverse=True)  # the small ones fill what is left between the large ones
    splits: list[Split | None] = [None] * len(texts)
    for example in largest:
        splits[taken[example]] = "train"
    total = Counter(labels[example] for example in taken)
    shares: Mapping[Split, int] = {"test": plan.test, "dev": plan.dev}
    room = {split: {label: count * share // 100 for label, count in total.items()} for split, share in shares.items()}
    for group in others:
        own = Counter(labels[taken[example]] for example in group)
        fits = (split for split, left in room.items() if all(count <= left[label] for label, count in own.items()))
        chosen: Split = next(fits, "train")
        for example in group:
            splits[taken[example]] = chosen
            if chosen != "train":
                room[chosen][labels[taken[example]]] -= 1
    return splits


def split_by_name(name: str) -> Split:
    """Put about a tenth of all names in test and a tenth in development. A name is always in the same split."""
    place = random.Random(f"split of {name}").random()  # noqa: S311, this is not about secrets
    return "test" if place < 1 / 10 else "dev" if place < 2 / 10 else "train"


def _draw(labels: Sequence[str], plan: SplitPlan) -> list[int]:
    """Return the places of the items to take. A smaller number gives a part of what a larger one gives."""
    if plan.items == "all":
        return list(range(len(labels)))
    if plan.items > len(labels):
        msg = f"{plan.items} items are asked for, and there are only {len(labels)}"
        raise ValueError(msg)
    order = list(range(len(labels)))
    random.Random(f"items {plan.seed}").shuffle(order)  # noqa: S311, this is not about secrets
    return sorted(_evenly(order, labels)[: plan.items])


def _evenly(order: Sequence[int], labels: Sequence[str]) -> list[int]:
    """Mix the labels, so that any first part has them in about the same shares as the whole."""
    total = Counter(labels)
    seen: Counter[str] = Counter()
    places = {}
    for example in order:
        label = labels[example]
        places[example] = (seen[label] + 0.5) / total[label]
        seen[label] += 1
    return sorted(order, key=places.__getitem__)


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
