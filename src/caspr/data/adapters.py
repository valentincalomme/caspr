"""Says what the fields of a dataset mean, and which of its records are usable.

Spec: specs/data/pipeline.md
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from caspr.data.records import (
    LANGUAGES,
    Answer,
    At,
    Choice,
    Dataset,
    Dropped,
    Label,
    Language,
    Origin,
    Record,
    Segment,
    Text,
    divide,
)
from caspr.data.sources import Raw, Source, collect
from caspr.data.splits import Split, SplitPlan


class UnusableError(Exception):
    """Something about one raw record that makes it unusable. It is dropped, and the reason is counted."""


@dataclass(frozen=True, kw_only=True)
class TakeSegment:
    """Copies a text into a segment."""

    key: str
    into: str


@dataclass(frozen=True, kw_only=True)
class Take:
    """Copies a field into a label. `values` translates what the dataset says, and drops what isn't in it."""

    key: str
    into: str
    answer: type[Choice | Text] = Choice
    at: At | None = None
    values: Mapping[str, str] | None = None

    def labels(self, raw: Raw) -> Iterable[Label]:
        """Make one label."""
        found = _field(raw, self.key)
        if not found:
            reason = f"no {self.into}"
            raise UnusableError(reason)
        if self.values is not None:
            if found not in self.values:
                reason = f"unknown {self.into}"
                raise UnusableError(reason)
            found = self.values[found]
        yield Label(self.into, self.answer(found), self.at)


@dataclass(frozen=True, kw_only=True)
class Derive:
    """Computes answers and their places from the raw record. The function can raise `UnusableError`."""

    into: str
    function: Callable[[Raw], Iterable[tuple[Answer, At | None]]]

    def labels(self, raw: Raw) -> Iterable[Label]:
        """Make as many labels as the function gives."""
        for answer, at in self.function(raw):
            yield Label(self.into, answer, at)


@dataclass(frozen=True, kw_only=True)
class Constant:
    """Gives every record the same label, such as its language."""

    into: str
    answer: Answer
    at: At | None = None

    def labels(self, _: Raw) -> Iterable[Label]:
        """Make the same label."""
        yield Label(self.into, self.answer, self.at)


def written_in(language: Language) -> Constant:
    """Say in which language every record is, for a dataset that is read in one language at a time."""
    return Constant(into="language", answer=Choice(LANGUAGES[language]))


@dataclass(frozen=True, kw_only=True)
class Adapter:
    """Turns one raw record into a record.

    `belongs_with` names more fields with texts that have to stay in the same split. `clean` is done to every text
    before anything else. `name` is the field with the name of a record in its dataset.
    """

    segments: tuple[TakeSegment, ...]
    labels: tuple[Take | Derive | Constant, ...] = ()
    belongs_with: tuple[str, ...] = ()
    clean: Callable[[str], str] = str.strip
    name: str | None = None

    def __post_init__(self) -> None:
        """Refuse to make records without text."""
        if not self.segments:
            msg = "an adapter needs at least one segment"
            raise ValueError(msg)

    @property
    def provides(self) -> frozenset[str]:
        """The labels that a record can have. So a task that needs another one is refused before any data is read."""
        return frozenset(operation.into for operation in self.labels)

    def adapt(self, raw: Raw, *, source: str, position: int) -> Record | Dropped:
        """Make a record, or say why that can't be done."""
        name = None if self.name is None else _field(raw, self.name)
        origin = Origin(source=source, position=position, name=name)
        try:
            segments = tuple(Segment(name=one.into, text=self._text(raw, one.key)) for one in self.segments)
            belongs_with = frozenset(self._text(raw, key) for key in self.belongs_with)
            labels = tuple(label for operation in self.labels for label in operation.labels(raw))
        except UnusableError as unusable:
            return Dropped(origin=origin, reason=str(unusable))
        return Record(origin=origin, segments=segments, labels=labels, belongs_with=belongs_with)

    def _text(self, raw: Raw, key: str) -> str:
        text = self.clean(_field(raw, key))
        if not text:
            reason = "empty text"
            raise UnusableError(reason)
        return text


class Filter(Protocol):
    """Says which records are usable."""

    @property
    def reason(self) -> str:
        """Why the others are dropped, for the report."""

    def keep(self, record: Record, /) -> bool:
        """Say whether to keep this record."""


@dataclass(frozen=True, kw_only=True)
class Length:
    """Keeps records of which every text has a number of characters in this range."""

    at_least: int = 1
    at_most: int | None = None

    @property
    def reason(self) -> str:
        """The range that it isn't in."""
        until = "" if self.at_most is None else f" to {self.at_most}"
        return f"not {self.at_least}{until} characters" if until else f"under {self.at_least} characters"

    def keep(self, record: Record, /) -> bool:
        """Count the characters of every segment."""
        lengths = [len(segment.text) for segment in record.segments]
        return min(lengths) >= self.at_least and (self.at_most is None or max(lengths) <= self.at_most)


@dataclass(frozen=True, kw_only=True)
class Corpus:
    """One dataset: how to open it, what its fields mean, and which records are usable. Nothing is read yet."""

    name: str
    open: Callable[[], Source[Raw]]
    adapter: Adapter
    filters: Sequence[Filter] = ()
    at_most: int | None = None  # raw records, for a source that doesn't end

    def read(self, plan: SplitPlan, *, needs: frozenset[str] = frozenset()) -> Dataset:
        """Read everything and give every record its split. Refuses before reading if a needed label is not there."""
        refuse_missing(needs, self.adapter.provides, name=self.name)
        kept: list[Record] = []
        dropped: list[Dropped] = []
        for position, raw in enumerate(collect(self.open(), at_most=self.at_most)):
            made = self.adapter.adapt(raw, source=self.name, position=position)
            if isinstance(made, Dropped):
                dropped.append(made)
            elif failed := next((one for one in self.filters if not one.keep(made)), None):
                dropped.append(Dropped(origin=made.origin, reason=failed.reason))
            else:
                kept.append(made)
        return divide(kept, plan, dropped=dropped)


def read_together(corpora: Iterable[Corpus], plan: SplitPlan, *, needs: frozenset[str] = frozenset()) -> Dataset:
    """Read several datasets as one, such as one per language. Each keeps the split that it has by itself.

    If a text would then be in two splits, only the records of the first dataset that has it are kept.
    """
    placed: dict[str, Split] = {}
    kept: dict[Split, list[Record]] = {}
    dropped: list[Dropped] = []
    for corpus in corpora:
        dataset = corpus.read(plan, needs=needs)
        dropped += dataset.dropped
        for split, records in dataset.splits.items():
            own = kept.setdefault(split, [])
            for record in records:
                if any(placed.setdefault(text, split) != split for text in record.texts()):
                    dropped.append(Dropped(origin=record.origin, reason="its text is in another split"))
                else:
                    own.append(record)
    return Dataset(splits={split: tuple(records) for split, records in kept.items()}, dropped=tuple(dropped))


def refuse_missing(needs: frozenset[str], provides: frozenset[str], *, name: str) -> None:
    """Raise an error if a label is needed that is not there."""
    if missing := sorted(needs - provides):
        there = ", ".join(sorted(provides)) or "none"
        msg = f"'{name}' doesn't provide the label {', '.join(missing)}, only: {there}"
        raise ValueError(msg)


def _field(raw: Raw, key: str) -> str:
    """Return a field as text. One that doesn't exist is a mistake in the adapter."""
    if key not in raw:
        msg = f"there is no field '{key}', only {', '.join(raw)}"
        raise ValueError(msg)
    found = raw[key]
    return "" if found is None else str(found)
