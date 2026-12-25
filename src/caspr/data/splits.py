"""Divides examples over training, development and test, without sharing a text.

Spec: specs/data/splits.md
"""

import random
from collections.abc import Collection, Sequence
from typing import Literal

type Split = Literal["train", "dev", "test"]


def split_by_text(texts: Sequence[Collection[str]], *, test: int, dev: int, seed: int) -> list[Split]:
    """Return the split of every example, given all texts that belong to it."""
    groups = _connected(texts)
    groups.sort(key=len)
    in_training = groups[-1:]
    others = groups[:-1]
    random.Random(f"split {seed}").shuffle(others)  # noqa: S311, this is not about secrets
    splits: list[Split] = ["train"] * len(texts)
    room: dict[Split, int] = {"test": test, "dev": dev, "train": sum(map(len, in_training + others))}
    for group in others:
        chosen = next(split for split, left in room.items() if len(group) <= left)
        room[chosen] -= len(group)
        for example in group:
            splits[example] = chosen
    return splits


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
