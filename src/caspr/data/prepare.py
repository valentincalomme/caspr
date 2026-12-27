"""Self-supervised steps: they change a text and add labels that follow from it, so the data needs no labels.

Spec: specs/data/prepare.md
"""

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from caspr.core.requests import Rank
from caspr.data.records import At, Choice, Label, Record, Text

TRIES = 20  # a change can by chance leave a text as it is, such as when shuffling "no no yes"

type Draw = Callable[[], str]  # gives a random text of the same split
type Change = Callable[[str, Draw, random.Random], str]


def each_text(records: Sequence[Record]) -> list[Record]:
    """Return every text once, as a record of its own. It keeps the labels that are about this one text."""
    found: dict[str, Record] = {}
    for record in records:
        for number, segment in enumerate(record.segments):
            labels = tuple(
                replace(label, at=label.at and replace(label.at, segment=0))
                for label in record.labels
                if (len(record.segments) == 1 if label.at is None else label.at.segment == number)
            )
            alone = replace(record, segments=(replace(segment, name="text"),), labels=labels)
            found.setdefault(segment.text, alone)
    return list(found.values())


@dataclass(frozen=True, kw_only=True)
class ChangeText:
    """Changes about half of the texts, chosen at random, and adds a label that says whether this one was.

    For records of one text. Labels about a stretch are dropped, because the characters have moved.
    """

    concept: str
    change: Change

    @property
    def adds(self) -> frozenset[str]:
        """Whether the text was changed."""
        return frozenset({self.concept})

    def fits(self, record: Record, /) -> bool:
        """Leave out a text that the change leaves as it is, such as a single word when words are shuffled."""
        text = _only_text(record)
        return self._changed(text, lambda: text, random.Random(text)) is not None  # noqa: S311, not about secrets

    def __call__(self, record: Record, others: Sequence[Record], /, *, rng: random.Random) -> Record:
        """Change it or not."""
        text = _only_text(record)
        changed = self._changed(text, lambda: _only_text(rng.choice(others)), rng) if rng.random() < 1 / 2 else None
        said = Label(self.concept, Choice("no" if changed is None else "yes"))
        return _with_text(record, text if changed is None else changed, (said,))

    def _changed(self, text: str, draw: Draw, rng: random.Random) -> str | None:
        made = (self.change(text, draw, rng) for _ in range(TRIES))
        return next((one for one in made if one not in {text, ""}), None)


@dataclass(frozen=True, kw_only=True)
class HideCharacters:
    """Picks characters to hide: a share of every segment, and at least one."""

    concept: str
    share: float

    @property
    def adds(self) -> frozenset[str]:
        """The characters that were there."""
        return frozenset({self.concept})

    def fits(self, _: Record, /) -> bool:
        """Every text has characters."""
        return True

    def __call__(self, record: Record, _: Sequence[Record], /, *, rng: random.Random) -> Record:
        """Add a label at every chosen character."""
        labels = [
            Label(self.concept, Text(segment.text[place]), At(number, place, place + 1))
            for number, segment in enumerate(record.segments)
            for place in sorted(rng.sample(range(len(segment.text)), k=max(1, round(self.share * len(segment.text)))))
        ]
        return replace(record, labels=(*record.labels, *labels))


@dataclass(frozen=True, kw_only=True)
class HideWord:
    """Picks one word to hide."""

    concept: str

    @property
    def adds(self) -> frozenset[str]:
        """The word that was there."""
        return frozenset({self.concept})

    def fits(self, record: Record, /) -> bool:
        """Leave out what has no context left without the word."""
        return len(record.words()) > 1

    def __call__(self, record: Record, _: Sequence[Record], /, *, rng: random.Random) -> Record:
        """Add a label at the chosen word."""
        at = rng.choice(record.words())
        hidden = Text(record.segments[at.segment].text[at.start : at.end])
        return replace(record, labels=(*record.labels, Label(self.concept, hidden, at)))


@dataclass(frozen=True, kw_only=True)
class RemoveSpaces:
    """Removes all spaces, and adds a label at every place where one was and at as many others, as far as there are.

    For records of one text. Labels about a stretch are dropped, because the characters have moved.
    """

    concept: str

    @property
    def adds(self) -> frozenset[str]:
        """Whether there was a space after a character."""
        return frozenset({self.concept})

    def fits(self, record: Record, /) -> bool:
        """Leave out texts without spaces."""
        return len(_only_text(record).split()) > 1

    def __call__(self, record: Record, _: Sequence[Record], /, *, rng: random.Random) -> Record:
        """Join the words."""
        words = _only_text(record).split()
        joined = "".join(words)
        ends = [sum(map(len, words[:number])) - 1 for number in range(1, len(words))]
        others = [place for place in range(len(joined) - 1) if place not in ends]
        chosen = sorted([*ends, *rng.sample(others, min(len(ends), len(others)))])
        labels = [
            Label(self.concept, Choice("yes" if place in ends else "no"), At(0, place, place + 1)) for place in chosen
        ]
        return _with_text(record, joined, labels)


@dataclass(frozen=True, kw_only=True)
class ShuffleSegments:
    """Puts the segments in a random order. The labels move along, and a rank says what the order was."""

    concept: str

    @property
    def adds(self) -> frozenset[str]:
        """Which segment came first, second and so on."""
        return frozenset({self.concept})

    def fits(self, record: Record, /) -> bool:
        """One segment has no order."""
        return len(record.segments) > 1

    def __call__(self, record: Record, _: Sequence[Record], /, *, rng: random.Random) -> Record:
        """Shuffle them. All orders are equally likely, also the original one."""
        old = rng.sample(range(len(record.segments)), k=len(record.segments))
        new = {number: place for place, number in enumerate(old)}
        moved = [
            replace(label, at=label.at and replace(label.at, segment=new[label.at.segment])) for label in record.labels
        ]
        ranks = [Label(self.concept, Rank(number + 1), At(place)) for place, number in enumerate(old)]
        return replace(record, segments=tuple(record.segments[number] for number in old), labels=(*moved, *ranks))


def shuffle_characters(text: str, _: Draw, rng: random.Random) -> str:
    """Put all characters in another order, spaces included."""
    return "".join(rng.sample(text, k=len(text)))


def shuffle_words(text: str, _: Draw, rng: random.Random) -> str:
    """Put the words in another order."""
    words = text.split()
    return " ".join(rng.sample(words, k=len(words)))


def shuffle_in_words(text: str, _: Draw, rng: random.Random) -> str:
    """Shuffle the characters of every word. The words stay where they are."""
    return " ".join("".join(rng.sample(word, k=len(word))) for word in text.split())


def reverse_characters(text: str, _: Draw, __: random.Random) -> str:
    """Write the text from back to front."""
    return text[::-1]


def reverse_in_words(text: str, _: Draw, __: random.Random) -> str:
    """Write every word from back to front."""
    return " ".join(word[::-1] for word in text.split())


def random_characters(text: str, draw: Draw, rng: random.Random) -> str:
    """Take as many characters, each from a random text."""
    return "".join(rng.choice(draw()) for _ in text)


def random_words(text: str, draw: Draw, rng: random.Random) -> str:
    """Take as many words, each from a random text."""
    return " ".join(rng.choice(draw().split()) for _ in text.split())


def add_typo(text: str, draw: Draw, rng: random.Random) -> str:
    """Drop, double or replace one character, or swap it with the next one."""
    place = rng.randrange(len(text))
    before, here, after = text[:place], text[place], text[place + 1 :]
    typos = (after, here * 2 + after, rng.choice(draw()) + after, after[:1] + here + after[1:])
    return before + rng.choice(typos)


def drop_word(text: str, _: Draw, rng: random.Random) -> str:
    """Leave out one word."""
    words = text.split()
    del words[rng.randrange(len(words))]
    return " ".join(words)


CHANGES: Mapping[str, Change] = {
    "shuffled characters": shuffle_characters,
    "shuffled words": shuffle_words,
    "shuffled in words": shuffle_in_words,
    "reversed characters": reverse_characters,
    "reversed in words": reverse_in_words,
    "random characters": random_characters,
    "random words": random_words,
    "typo": add_typo,
    "dropped word": drop_word,
}


def _only_text(record: Record) -> str:
    (segment,) = record.segments
    return segment.text


def _with_text(record: Record, text: str, labels: Sequence[Label]) -> Record:
    kept = [label for label in record.labels if label.at is None or label.at.start is None]
    (segment,) = record.segments
    return replace(record, segments=(replace(segment, text=text),), labels=(*kept, *labels))
