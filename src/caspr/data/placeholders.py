"""Puts placeholders in the place of words, and words in the place of placeholders.

Spec: specs/data/placeholders.md
"""

import random
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, Self

from caspr.core.tokens import Token
from caspr.data.records import At, Choice, Placeholder, Record, Segment
from caspr.data.segments import SPAN

BRACKETS = re.compile(r"\[([^\[\]]*)\]")

type Find = Callable[[Record], Iterable[tuple[At, Token]]]  # stretches, and what a placeholder would say there
type Instead = str | Placeholder  # a placeholder starts at 0 here, because it has no place yet


def hide(token: Token, keys: frozenset[str]) -> Token:
    """Leave out features with these keys, also those of features."""
    return token.with_features(
        [
            (replace(feature, token=hide(feature.token, keys)), weight)
            for feature, weight in token.features
            if feature.token.key not in keys
        ]
    )


class Words:
    """Words by what a placeholder says that stands for them. A placeholder that says nothing stands for any of them."""

    def __init__(self, words: Mapping[Token, Sequence[str]]) -> None:
        """Take the words as often as they occur, because that is how often each is drawn."""
        for token, own in words.items():
            if not own or not all(own):
                msg = f"there have to be words for a placeholder that says {_said(token)}, and none can be empty"
                raise ValueError(msg)
        self._words = {SPAN: tuple(word for own in words.values() for word in own), **words}

    @classmethod
    def labeled(cls, records: Iterable[Record], concept: str) -> Self:
        """Take every stretch of these records that has a label of this concept."""
        found: defaultdict[Token, list[str]] = defaultdict(list)
        for record in records:
            for at, token in stretches(concept)(record):
                found[token].append(_text(record, at))
        if not found:
            msg = f"no words have the label '{concept}', so there is nothing to replace"
            raise ValueError(msg)
        return cls(found)

    def draw(self, token: Token, *, rng: random.Random) -> str:
        """Return a random word for this placeholder."""
        return rng.choice(self._of(token))

    def average_length(self, token: Token) -> int:
        """Return one length for this placeholder, for where a random one won't do."""
        own = self._of(token)
        return max(1, round(sum(map(len, own)) / len(own)))

    def _of(self, token: Token) -> Sequence[str]:
        if token not in self._words:
            msg = f"there are no words for a placeholder that says {_said(token)}"
            raise ValueError(msg)
        return self._words[token]


class Put(Protocol):
    """Makes what comes in the place of a word, or of a placeholder."""

    def __call__(self, token: Token, /, *, rng: random.Random) -> Instead:
        """Return it. The token is what a placeholder would say there."""


@dataclass(frozen=True, kw_only=True)
class Typed:
    """A placeholder that says what stands there, as long as a random word of that type. `hidden` keys are left out."""

    words: Words
    hidden: frozenset[str] = frozenset()

    def __call__(self, token: Token, /, *, rng: random.Random) -> Placeholder:
        """Make it."""
        token = hide(token, self.hidden)
        return Placeholder(token=token, start=0, end=len(self.words.draw(token, rng=rng)))


@dataclass(frozen=True, kw_only=True)
class Generic:
    """A placeholder that only says that there is a word, as long as a random one of any type."""

    words: Words

    def __call__(self, _: Token, /, *, rng: random.Random) -> Placeholder:
        """Make it."""
        return Placeholder(token=SPAN, start=0, end=len(self.words.draw(SPAN, rng=rng)))


class Removed:
    """Nothing."""

    def __call__(self, _: Token, /, *, rng: random.Random) -> str:  # noqa: ARG002, the others need it
        """Leave the word out."""
        return ""


@dataclass(frozen=True, kw_only=True)
class Replaced:
    """A random word of the same type."""

    words: Words

    def __call__(self, token: Token, /, *, rng: random.Random) -> str:
        """Choose it."""
        return self.words.draw(token, rng=rng)


@dataclass(frozen=True, kw_only=True)
class Substitute:
    """A step before anything is asked: puts something else in the place of words, or of placeholders.

    `find` says of which. Every word is replaced with a chance of `share`, everywhere in the record or nowhere.
    """

    find: Find
    put: Put
    share: float

    def __post_init__(self) -> None:
        """Refuse a share that isn't one."""
        if not 0 < self.share <= 1:
            msg = f"share has to be above 0 and at most 1, got {self.share}"
            raise ValueError(msg)

    @property
    def adds(self) -> frozenset[str]:
        """No labels. Those that are there move along."""
        return frozenset()

    def fits(self, record: Record, /) -> bool:
        """Leave out a record if a text could end up empty."""
        everything = replace(self, share=1)(record, (), rng=random.Random(0))  # noqa: S311, not about secrets
        return all(segment.text for segment in everything.segments)

    def __call__(self, record: Record, _: Sequence[Record], /, *, rng: random.Random) -> Record:
        """Return the changed record. The same word gets the same thing everywhere."""
        instead: dict[tuple[Token, str], Instead | None] = {}
        places: dict[At, Instead] = {}
        for at, token in _apart(self.find(record)):
            word = token, _text(record, at)
            if word not in instead:
                instead[word] = self.put(token, rng=rng) if rng.random() < self.share else None
            if (new := instead[word]) is not None:
                places[at] = new
        return substitute(record, places)


def stretches(concept: str) -> Find:
    """Find the stretches with a label of this concept. The placeholder has the label as a feature."""

    def find(record: Record) -> Iterator[tuple[At, Token]]:
        for label in record.about(concept):
            if label.at is not None and label.at.start is not None and isinstance(label.answer, Choice):
                yield label.at, SPAN.with_features(f"{concept}:{label.answer.value}")

    return find


def placeholders(record: Record) -> Iterator[tuple[At, Token]]:
    """Find the placeholders that are in a text already, as in a template."""
    for number, segment in enumerate(record.segments):
        for one in segment.placeholders:
            yield At(number, one.start, one.end), one.token


def template(text: str, *, name: str) -> Segment:
    """Read a text such as "a [means concept:animal] runs". A placeholder has a length of 1 until it gets another one.

    Between brackets are its features, with a comma in between. Without a role, it is `has_property`.
    """
    written = ""
    found = []
    for number, part in enumerate(BRACKETS.split(text)):  # plain text and what is in brackets take turns
        if number % 2:
            found.append(Placeholder(token=_read(part), start=len(written), end=len(written) + 1))
            written += " "
        elif "[" in part or "]" in part:
            msg = f"a bracket in '{text}' has no other half"
            raise ValueError(msg)
        else:
            written += part
    return Segment(name=name, text=written, placeholders=tuple(found))


def substitute(record: Record, instead: Mapping[At, Instead]) -> Record:
    """Put something else at these places, which don't overlap. Labels and other placeholders move along."""
    changes = [
        _Changes(segment, {(at.start or 0, at.end or 0): new for at, new in instead.items() if at.segment == number})
        for number, segment in enumerate(record.segments)
    ]
    labels = []
    for label in record.labels:
        if label.at is None or label.at.start is None or label.at.end is None:
            labels.append(label)
        elif (moved := changes[label.at.segment].move(label.at.start, label.at.end)) is not None:
            labels.append(replace(label, at=At(label.at.segment, *moved)))
    return replace(record, segments=tuple(own.segment() for own in changes), labels=tuple(labels))


class _Changes:
    """What is replaced in one segment, in the order of the text."""

    def __init__(self, segment: Segment, instead: Mapping[tuple[int, int], Instead]) -> None:
        self._old = segment
        kept = [(one.start, one.end) for one in segment.placeholders if (one.start, one.end) not in instead]
        gone = _places(at for at, new in instead.items() if not new)
        filled = _places([*kept, *(at for at, new in instead.items() if new)])
        spaces = {(place, place + 1): "" for place in _left_over(segment.text, gone, filled)}
        self._new = dict(sorted({**instead, **spaces}.items(), key=lambda change: change[0]))

    def move(self, start: int, end: int) -> tuple[int, int] | None:
        """Say where a stretch is now. None if it is gone, or if it began or ended inside what was replaced."""
        if any(first < place < last for first, last in self._new for place in (start, end)):
            return None
        now = self._shift(start), self._shift(end)
        return now if now[0] < now[1] else None

    def segment(self) -> Segment:
        """Write the new text."""
        text = ""
        done = 0
        for (start, end), one in self._new.items():
            text += self._old.text[done:start] + (" " * one.end if isinstance(one, Placeholder) else one)
            done = end
        new = [
            replace(put, start=self._shift(start), end=self._shift(start) + put.end)
            for (start, _), put in self._new.items()
            if isinstance(put, Placeholder)
        ]
        old = [
            replace(one, start=moved[0], end=moved[1])
            for one in self._old.placeholders
            if (one.start, one.end) not in self._new and (moved := self.move(one.start, one.end)) is not None
        ]
        return replace(
            self._old,
            text=text + self._old.text[done:],
            placeholders=tuple(sorted([*new, *old], key=lambda one: one.start)),
        )

    def _shift(self, place: int) -> int:
        """Count what became longer or shorter before a place."""
        return place + sum(_length(new) - (end - start) for (start, end), new in self._new.items() if end <= place)


def _places(changed: Iterable[tuple[int, int]]) -> frozenset[int]:
    return frozenset(place for start, end in changed for place in range(start, end))


def _length(new: Instead) -> int:
    return new.end if isinstance(new, Placeholder) else len(new)


def _left_over(text: str, gone: frozenset[int], filled: frozenset[int]) -> list[int]:
    """Find the spaces that only stood around what is gone, so that no double one shows that something is missing."""
    spaces = {place for place, character in enumerate(text) if character == " "} - filled
    found = []
    last = -1  # the last place before this one that stays
    for place in range(len(text)):
        if place in gone:
            continue
        if place in spaces and place - last > 1 and (last == -1 or last in spaces):
            found.append(place)
        else:
            last = place
    if last in spaces and last < len(text) - 1:
        found.append(last)
    return found


def _apart(found: Iterable[tuple[At, Token]]) -> Iterator[tuple[At, Token]]:
    """Go through the stretches in the order of the text. Of those that overlap, take the first and longest."""
    ends: defaultdict[int, int] = defaultdict(int)
    for at, token in sorted(found, key=lambda one: (one[0].segment, one[0].start or 0, -(one[0].end or 0))):
        if (at.start or 0) >= ends[at.segment]:
            ends[at.segment] = at.end or 0
            yield at, token


def _text(record: Record, at: At) -> str:
    """Return what is written there, which is nothing for a placeholder."""
    return record.segments[at.segment].text[at.start : at.end].strip()


def _read(inside: str) -> Token:
    token = SPAN
    for one in filter(None, map(str.strip, inside.split(","))):
        role, _, said = one.partition(" ")
        token = token.feature("has_property", one) if ":" in role else token.feature(role, said)
    return token


def _said(token: Token) -> str:
    return ", ".join(f"'{feature.role.value} {feature.token}'" for feature, _ in token.features) or "nothing"
