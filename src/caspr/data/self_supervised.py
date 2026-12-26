"""Self-supervised tasks: the text itself gives the answer, so no labels are needed.

Spec: specs/data/tasks.md
"""

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import ClassVar

from caspr.core.requests import Example, Input
from caspr.core.tokens import Token
from caspr.data.items import Item
from caspr.data.segments import Segment, SegmentInput
from caspr.data.tasks import NO, YES, ask

TEXT = Token(segment="text")
FIRST_HALF, SECOND_HALF = Token(segment="first_half"), Token(segment="second_half")
HIDDEN = Token(placeholder="character")

TRIES = 20  # a change can by chance leave a text as it is, such as when shuffling "no no yes"

type Draw = Callable[[], str]  # gives a random text of the same split
type Change = Callable[[str, Draw, random.Random], str]


def usable_texts(items: Sequence[Item], fits: Callable[[str], bool] = bool) -> list[Item]:
    """Return every text once that something can be asked about, as an item of its own."""
    found = {segment.text: item.origin for item in items for segment in item.segments}
    return [
        Item(origin=origin, segments=(Segment(token=TEXT, text=text),)) for text, origin in found.items() if fits(text)
    ]


@dataclass(frozen=True, kw_only=True)
class ChangedOrNot:
    """Was the text changed? That is done to half of the texts, chosen at random."""

    task: Token
    change: Change

    varies: ClassVar[bool] = True

    def usable(self, items: Sequence[Item], /) -> list[Item]:
        """Leave out a text that the change leaves as it is, such as a single word when words are shuffled."""
        return usable_texts(items, lambda text: self._changed(text, lambda: text, random.Random(text)) is not None)  # noqa: S311

    def examples(self, item: Item, others: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Make one example."""
        text = _text(item)
        changed = self._changed(text, lambda: _text(rng.choice(others)), rng) if rng.random() < 1 / 2 else None
        shown = _input(text if changed is None else changed)
        return [ask(shown, self.task, 0, shown.length, (YES, NO), NO if changed is None else YES)]

    def _changed(self, text: str, draw: Draw, rng: random.Random) -> str | None:
        made = (self.change(text, draw, rng) for _ in range(TRIES))
        return next((one for one in made if one not in {text, ""}), None)


@dataclass(frozen=True, kw_only=True)
class HiddenCharacter:
    """Which character was here? A placeholder takes its place."""

    task: Token
    candidates: tuple[Token, ...]
    share: float  # of all characters. At least one per text

    varies: ClassVar[bool] = True

    def usable(self, items: Sequence[Item], /) -> list[Item]:
        """Return every text."""
        return usable_texts(items)

    def examples(self, item: Item, _: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Hide some characters, and ask for each of them. They are all hidden together."""
        text = _text(item)
        places = sorted(rng.sample(range(len(text)), k=max(1, round(self.share * len(text)))))
        hidden = Input(
            tokens=tuple(
                replace(one, token=HIDDEN) if place in places else one for place, one in enumerate(_input(text).tokens)
            )
        )
        return [
            ask(hidden, self.task, place, place + 1, self.candidates, Token(character=text[place])) for place in places
        ]


@dataclass(frozen=True, kw_only=True)
class MissingSpace:
    """Was there a space after this character? All spaces are removed from the text."""

    task: Token

    varies: ClassVar[bool] = True

    def usable(self, items: Sequence[Item], /) -> list[Item]:
        """Leave out texts without spaces."""
        return usable_texts(items, _has_words)

    def examples(self, item: Item, _: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Ask about every place where a space was, and as many others, as far as there are."""
        words = _text(item).split()
        joined = _input("".join(words))
        ends = [sum(map(len, words[:number])) - 1 for number in range(1, len(words))]
        others = [place for place in range(joined.length - 1) if place not in ends]
        chosen = sorted([*ends, *rng.sample(others, min(len(ends), len(others)))])
        return [ask(joined, self.task, place, place + 1, (YES, NO), YES if place in ends else NO) for place in chosen]


@dataclass(frozen=True, kw_only=True)
class SameText:
    """Are these two halves of one text? Half of the time, the second one is of another text."""

    task: Token

    varies: ClassVar[bool] = True

    def usable(self, items: Sequence[Item], /) -> list[Item]:
        """Leave out texts of one word."""
        return usable_texts(items, _has_words)

    def examples(self, item: Item, others: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Split the text between two words, at random."""
        first, second = _halves(_text(item), rng)
        shown = second
        if rng.random() < 1 / 2:
            drawn = (_halves(_text(rng.choice(others)), rng) for _ in range(TRIES))
            shown = next((half for start, half in drawn if half != second and start != first), second)
        text = SegmentInput()([Segment(token=FIRST_HALF, text=first), Segment(token=SECOND_HALF, text=shown)])
        return [ask(text, self.task, 0, text.length, (YES, NO), YES if shown == second else NO)]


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


def _input(text: str) -> Input:
    return SegmentInput()([Segment(token=TEXT, text=text)])


def _text(item: Item) -> str:
    return item.segments[0].text


def _has_words(text: str) -> bool:
    return len(text.split()) > 1


def _halves(text: str, rng: random.Random) -> tuple[str, str]:
    words = text.split()
    place = rng.randrange(1, len(words))
    return " ".join(words[:place]), " ".join(words[place:])
