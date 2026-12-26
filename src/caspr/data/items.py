"""One text or several with what is known about them, whatever source they come from.

Spec: specs/data/items.md
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from caspr.core.tokens import Token
from caspr.data.segments import Segment
from caspr.data.splits import Split, SplitPlan, draw, split_by_text

type Language = Literal["en", "nl"]
type DropReason = Literal["unknown label", "empty text"]


@dataclass(frozen=True, kw_only=True)
class Origin:
    """Where something comes from. All translations share the item."""

    source: str
    item: str
    line: int
    language: Language


@dataclass(frozen=True, kw_only=True)
class Label:
    """What is known about a stretch of the text, such as `topic:sport`. Without a start and end: about all of it."""

    field: str
    value: Token
    start: int = 0
    end: int | None = None


@dataclass(frozen=True, kw_only=True)
class Item:
    """One or more segments of text that belong together. The labels count positions through all segments."""

    origin: Origin
    segments: tuple[Segment, ...]
    labels: tuple[Label, ...] = ()
    belongs_with: frozenset[str] = frozenset()  # texts that have to stay in the same split, such as translations

    def texts(self) -> frozenset[str]:
        """Return everything that may not return in another split."""
        return self.belongs_with | {segment.text for segment in self.segments}

    def about(self, field: str) -> tuple[Label, ...]:
        """Return the labels of one field."""
        return tuple(label for label in self.labels if label.field == field)


@dataclass(frozen=True, kw_only=True)
class Dropped:
    """A line that can't be used, and why."""

    origin: Origin
    reason: DropReason


@dataclass(frozen=True, kw_only=True)
class Dataset:
    """What one source gives, and in which split every item is. Tasks can't change that."""

    splits: Mapping[Split, tuple[Item, ...]]
    dropped: tuple[Dropped, ...] = ()

    def items(self) -> tuple[Item, ...]:
        """Return the items of all splits."""
        return tuple(item for items in self.splits.values() for item in items)

    def values(self, field: str) -> tuple[Token, ...]:
        """Return every value that a field has, in a fixed order. These are the candidates of a task about it."""
        return tuple(sorted({label.value for item in self.items() for label in item.about(field)}, key=str))

    def report(self) -> str:
        """Count what is there and what is not."""
        lines = [f"{len(self.items())} items, {len(self.dropped)} dropped"]
        lines += [f"{split}: {len(items)}" for split, items in self.splits.items()]
        found = Counter(
            (split, label.field, str(label.value))
            for split, items in self.splits.items()
            for item in items
            for label in item.labels
        )
        lines += [f"{split} {field} {value}: {count}" for (split, field, value), count in sorted(found.items())]
        gone = Counter(drop.reason for drop in self.dropped)
        return "\n".join([*lines, *(f"dropped, {reason}: {count}" for reason, count in sorted(gone.items()))])


def divide(items: Sequence[Item], plan: SplitPlan, *, dropped: Sequence[Dropped] = ()) -> Dataset:
    """Give every item its split. Items that share a text get the same one."""
    chosen = split_by_text([item.texts() for item in items], _kinds(items, plan), plan)
    splits: tuple[Split, ...] = ("train", "dev", "test")
    return Dataset(
        splits={name: tuple(item for item, own in zip(items, chosen, strict=True) if own == name) for name in splits},
        dropped=tuple(dropped),
    )


def take(items: Sequence[Item], count: int, *, plan: SplitPlan) -> list[Item]:
    """Take some items of one split. A smaller count gives a part of a larger one, and stratified holds here too."""
    return [items[place] for place in draw(_kinds(items, plan), count, seed=str(plan.seed))]


def _kinds(items: Sequence[Item], plan: SplitPlan) -> list[str]:
    """Return what a stratified split keeps even. Several labels at once are a kind of their own."""
    field = plan.stratified_by
    if field is None:
        return [""] * len(items)
    return [" and ".join(sorted({str(label.value) for label in item.about(field)})) for item in items]
