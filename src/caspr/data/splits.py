"""Divides examples over training, development and test, without sharing a text.

Spec: specs/data/splits.md
"""

import random
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

type Split = Literal["train", "dev", "test"]


type Items = int | Literal["all"]


@dataclass(frozen=True, kw_only=True)
class SplitPlan:
    """Which percentage of the data goes where, and how many items of each part are used.

    A stratified plan keeps the share of every label the same, a random one leaves that to chance.
    """

    kind: Literal["random", "stratified"]
    train: int
    dev: int
    test: int
    seed: int
    train_items: Items = "all"
    dev_items: Items = "all"
    test_items: Items = "all"

    def __post_init__(self) -> None:
        """Refuse percentages that leave something over, and a run without anything to train or test on."""
        together = self.train + self.dev + self.test
        if together != 100:  # noqa: PLR2004, percent
            msg = f"train, dev and test have to be 100 percent together, got {together}"
            raise ValueError(msg)
        if self.train < 1 or self.dev < 0 or self.test < 1:
            msg = "train and test need at least 1 percent, and dev can't be below 0"
            raise ValueError(msg)
        for split, items in self.items().items():
            if items != "all" and items < 1:
                msg = f"{split}_items has to be at least 1, got {items}"
                raise ValueError(msg)

    def items(self) -> Mapping[Split, Items]:
        """Return how many items of each part are used."""
        return {"train": self.train_items, "dev": self.dev_items, "test": self.test_items}


def split_by_text(texts: Sequence[Collection[str]], labels: Sequence[str], plan: SplitPlan) -> list[Split | None]:
    """Return the split of every example, given all texts that belong to it. None: its split has enough without it."""
    if plan.kind == "random":
        labels = [""] * len(labels)  # one label for all, so there is nothing to keep even
    splits = _divide(texts, labels, plan)
    used: set[int] = set()
    for split, items in plan.items().items():
        own = [example for example, chosen in enumerate(splits) if chosen == split]
        used.update(own if items == "all" else _draw(own, labels, items, split=split, seed=plan.seed))
    return [split if example in used else None for example, split in enumerate(splits)]


def split_by_name(name: str) -> Split:
    """Put about a tenth of all names in test and a tenth in development. A name is always in the same split."""
    place = random.Random(f"split of {name}").random()  # noqa: S311, this is not about secrets
    return "test" if place < 1 / 10 else "dev" if place < 2 / 10 else "train"


def _divide(texts: Sequence[Collection[str]], labels: Sequence[str], plan: SplitPlan) -> list[Split]:
    """Give every example a split."""
    others = sorted(_connected(texts), key=len)[:-1]
    random.Random(f"split {plan.seed}").shuffle(others)  # noqa: S311, this is not about secrets
    if plan.kind == "stratified":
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


def _draw(own: list[int], labels: Sequence[str], items: int, *, split: Split, seed: int) -> list[int]:
    """Take some examples of one split. A smaller number gives a part of what a larger one gives."""
    if items > len(own):
        msg = f"{split}_items asks for {items} items, and {split} has only {len(own)}"
        raise ValueError(msg)
    random.Random(f"{split} items {seed}").shuffle(own)  # noqa: S311, this is not about secrets
    return _evenly(own, [labels[example] for example in own])[:items]


def _evenly(order: Sequence[int], labels: Sequence[str]) -> list[int]:
    """Mix the labels, so that any first part has them in about the same shares as the whole."""
    total = Counter(labels)
    seen: Counter[str] = Counter()
    places = {}
    for example, label in zip(order, labels, strict=True):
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
