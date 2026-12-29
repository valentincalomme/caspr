"""One text or several with what is known about them, whatever source they come from.

Spec: specs/data/records.md
"""

import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

from caspr.core.requests import Rank
from caspr.core.tokens import Token
from caspr.data.splits import Split, SplitPlan, draw, split_by_text

# Chinese characters, and the two scripts that Japanese adds to them. These languages have no spaces between words
UNSPACED = "\u3005\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
# Vowel signs in Hindi and Arabic, for example. Python doesn't count them as part of a word. The last two join letters
MARKS = "".join(one for one in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(one)[0] == "M")
JOINED = f"{MARKS}\u200c\u200d"
SPACED = rf"[^\W{UNSPACED}](?:[^\W{UNSPACED}]|[{JOINED}])*"  # a word in a language that has spaces
WORD = re.compile(rf"[{UNSPACED}]|{SPACED}|[^\w\s]")


@dataclass(frozen=True, kw_only=True)
class Placeholder:
    """A stretch of a text that has no characters. The token says what stands there, such as an animal."""

    token: Token
    start: int
    end: int


@dataclass(frozen=True, kw_only=True)
class Segment:
    """A text, and what it is, such as "premise". The number of a segment says which one, and not which comes first.

    Where a placeholder is, the text has spaces, so that everything has its position.
    """

    name: str
    text: str
    placeholders: tuple[Placeholder, ...] = ()

    def __post_init__(self) -> None:
        """Refuse a placeholder that isn't in the text, or that is where something else is."""
        free = 0
        for one in self.placeholders:
            if not free <= one.start < one.end <= len(self.text) or self.text[one.start : one.end].strip():
                msg = f"there is no room in '{self.text}' for a placeholder from {one.start} to {one.end}"
                raise ValueError(msg)
            free = one.end


@dataclass(frozen=True)
class At:
    """A place: a whole segment, or a stretch of one. The end is exclusive."""

    segment: int
    start: int | None = None
    end: int | None = None

    def __post_init__(self) -> None:
        """Refuse half a stretch, and an empty one."""
        whole = self.start is None and self.end is None
        if self.segment < 0 or not (
            whole or (self.start is not None and self.end is not None and 0 <= self.start < self.end)
        ):
            msg = f"a place needs a segment, and a start before its end or neither, got {self}"
            raise ValueError(msg)

    def covers(self, other: At | None) -> bool:
        """Say whether the other place is the same, or a stretch inside this one."""
        if other is None or other.segment != self.segment:
            return False
        if self.start is None or self.end is None or other.start is None or other.end is None:
            return self == other
        return self.start <= other.start and other.end <= self.end


@dataclass(frozen=True)
class Choice:
    """One value out of several, and then those that come next, nearest first. Values in one group are not compared."""

    value: str
    then: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Text:
    """Characters to be written. The properties say what this text is like, such as `language:english`."""

    value: str
    properties: frozenset[Token] = frozenset()


type Language = Literal["en", "nl", "fr", "de", "es", "zh", "ja", "ar", "hi", "fi"]
LANGUAGES: Mapping[Language, str] = {  # as in `language:dutch`
    "en": "english",
    "nl": "dutch",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "zh": "chinese",
    "ja": "japanese",
    "ar": "arabic",
    "hi": "hindi",
    "fi": "finnish",
}
type Answer = Choice | Text | Rank


@dataclass(frozen=True)
class Label:
    """Something that is known, and about which place. Without a place, it is about the whole record."""

    concept: str
    answer: Answer
    at: At | None = None


@dataclass(frozen=True, kw_only=True)
class Origin:
    """Where a record comes from: its position in the source, counted from 0, and its name there if it has one."""

    source: str
    position: int
    name: str | None = None


@dataclass(frozen=True, kw_only=True)
class Record:
    """One or more texts that belong together, with everything that is known about them."""

    origin: Origin
    segments: tuple[Segment, ...]
    labels: tuple[Label, ...] = ()
    belongs_with: frozenset[str] = frozenset()  # texts that have to stay in the same split, such as translations

    def __post_init__(self) -> None:
        """Refuse a record without text, and a label that points outside of it."""
        if not self.segments:
            msg = f"{self.origin} has no text"
            raise ValueError(msg)
        for label in self.labels:
            at = label.at
            if at is not None and (
                at.segment >= len(self.segments) or (at.end or 0) > len(self.segments[at.segment].text)
            ):
                msg = f"the label '{label.concept}' of {self.origin} is about {at}, which is not in the text"
                raise ValueError(msg)

    def texts(self) -> frozenset[str]:
        """Return everything that may not return in another split."""
        return self.belongs_with | {segment.text for segment in self.segments}

    def about(self, concept: str) -> tuple[Label, ...]:
        """Return the labels of one concept."""
        return tuple(label for label in self.labels if label.concept == concept)

    def words(self) -> list[At]:
        """Return the place of every word. Punctuation counts as one, and so do placeholders and Chinese characters."""
        return [
            At(number, *place)
            for number, segment in enumerate(self.segments)
            for place in sorted(
                [
                    *(found.span() for found in WORD.finditer(segment.text)),
                    *((one.start, one.end) for one in segment.placeholders),
                ]
            )
        ]


@dataclass(frozen=True, kw_only=True)
class Dropped:
    """A record that can't be used, and why."""

    origin: Origin
    reason: str


@dataclass(frozen=True, kw_only=True)
class Dataset:
    """What one source gives, and in which split every record is. Tasks can't change that."""

    splits: Mapping[Split, tuple[Record, ...]]
    dropped: tuple[Dropped, ...] = ()

    def records(self) -> tuple[Record, ...]:
        """Return the records of all splits."""
        return tuple(record for records in self.splits.values() for record in records)

    @cached_property
    def concepts(self) -> frozenset[str]:
        """What there are labels about."""
        return frozenset(label.concept for record in self.records() for label in record.labels)

    def values(self, concept: str) -> tuple[str, ...]:
        """Return every value that a concept has here, in a fixed order."""
        found = (label.answer for record in self.records() for label in record.about(concept))
        choices = [answer for answer in found if isinstance(answer, Choice)]
        return tuple(sorted({value for one in choices for value in (one.value, *(v for g in one.then for v in g))}))

    @cached_property
    def characters(self) -> tuple[str, ...]:
        """Return every character that occurs in the texts."""
        return _characters(segment.text for record in self.records() for segment in record.segments)

    def written(self, concept: str, properties: frozenset[Token]) -> tuple[str, ...]:
        """Return every character that occurs in labels with a text of this kind, such as translations into French."""
        answers = (label.answer for record in self.records() for label in record.about(concept))
        return _characters(one.value for one in answers if isinstance(one, Text) and properties <= one.properties)

    def report(self) -> str:
        """Count what is there and what is not."""
        lines = [f"{len(self.records())} records, {len(self.dropped)} dropped"]
        lines += [f"{split}: {len(records)}" for split, records in self.splits.items()]
        found = Counter(
            (split, label.concept, _said(label.answer))
            for split, records in self.splits.items()
            for record in records
            for label in record.labels
        )
        lines += [f"{split} {concept} {said}: {count}" for (split, concept, said), count in sorted(found.items())]
        gone = Counter(drop.reason for drop in self.dropped)
        return "\n".join([*lines, *(f"dropped, {reason}: {count}" for reason, count in sorted(gone.items()))])


def _characters(texts: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted({character for text in texts for character in text}))


def divide(records: Sequence[Record], plan: SplitPlan, *, dropped: Sequence[Dropped] = ()) -> Dataset:
    """Give every record its split. Records that share a text get the same one."""
    chosen = split_by_text([record.texts() for record in records], _kinds(records, plan), plan)
    splits: tuple[Split, ...] = ("train", "dev", "test")
    return Dataset(
        splits={
            name: tuple(record for record, own in zip(records, chosen, strict=True) if own == name) for name in splits
        },
        dropped=tuple(dropped),
    )


def take(records: Sequence[Record], count: int, *, plan: SplitPlan, part: int = 0) -> list[Record]:
    """Take some records of one split. A smaller count gives a part of a larger one, and stratified holds here too.

    Another part gives others. They don't overlap as long as there is enough data.
    """
    return [records[place] for place in draw(_kinds(records, plan), count, seed=str(plan.seed), part=part)]


def _said(answer: Answer) -> str:
    """Say what counts as the same label in a report. Texts are too different to count one by one."""
    match answer:
        case Choice():
            return answer.value
        case Text():
            return "text"
        case Rank():  # pragma: no branch, there is no other kind
            return f"rank {answer.value}"


def _kinds(records: Sequence[Record], plan: SplitPlan) -> list[str]:
    """Return what a stratified split keeps even. Several labels at once are a kind of their own."""
    concept = plan.stratified_by
    if concept is None:
        return [""] * len(records)
    return [" and ".join(sorted({_said(label.answer) for label in record.about(concept)})) for record in records]
