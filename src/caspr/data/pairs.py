"""Pairs of sentences with an answer, whatever dataset they come from.

Spec: specs/data/pairs.md
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.data.entailment import entailment_request
from caspr.data.segments import InputBuilder

type Split = Literal["train", "dev", "test"]
type Language = Literal["en", "nl"]
type DropReason = Literal["unknown label", "empty text"]


@dataclass(frozen=True, kw_only=True)
class Origin:
    """Where something comes from. All translations of a pair share the item."""

    source: str
    item: str
    line: int
    language: Language


@dataclass(frozen=True, kw_only=True)
class Pair:
    """Two sentences, and how the second follows from the first."""

    origin: Origin
    split: Split
    premise: str
    hypothesis: str
    answer: Token


@dataclass(frozen=True, kw_only=True)
class Dropped:
    """A line that can't be used, and why."""

    origin: Origin
    reason: DropReason


@dataclass(frozen=True, kw_only=True)
class Dataset:
    """What was read from one source."""

    pairs: tuple[Pair, ...]
    dropped: tuple[Dropped, ...]

    def split(self, name: Split) -> tuple[Pair, ...]:
        """Return the pairs of one split, in the order of the source."""
        return tuple(pair for pair in self.pairs if pair.split == name)

    def report(self) -> str:
        """Count what is there and what is not."""
        kept = Counter((pair.origin.language, pair.split, pair.answer.value) for pair in self.pairs)
        gone = Counter((drop.origin.language, drop.reason) for drop in self.dropped)
        lines = [f"{len(self.pairs) + len(self.dropped)} lines, {len(self.pairs)} pairs, {len(self.dropped)} dropped"]
        lines += [f"{' '.join(name)}: {count}" for name, count in sorted(kept.items())]
        lines += [f"{language} dropped, {reason}: {count}" for (language, reason), count in sorted(gone.items())]
        return "\n".join(lines)


def pair_examples(pairs: Sequence[Pair], *, build: InputBuilder) -> tuple[Example, ...]:
    """Turn pairs into examples, in the same order."""
    return tuple(
        Example(request=entailment_request(pair.premise, pair.hypothesis, build=build), answer=pair.answer)
        for pair in pairs
    )
