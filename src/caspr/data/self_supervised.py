"""Self-supervised tasks: the text itself gives the answer, so no labels are needed.

Spec: specs/data/tasks.md
"""

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from caspr.core.requests import Example, Input
from caspr.core.tokens import Token
from caspr.data.items import Item
from caspr.data.segments import Segment, SegmentInput
from caspr.data.tasks import NO, YES, ask

TEXT = Token(segment="text")
FIRST_HALF, SECOND_HALF = Token(segment="first_half"), Token(segment="second_half")
HIDDEN = Token(placeholder="character")

type Change = Callable[[str, Sequence[str], random.Random], str]  # from a text, and all texts of the same split


@dataclass(frozen=True, kw_only=True)
class ChangedOrNot:
    """Self-supervised: was the text changed? That is done to half of the texts, chosen at random."""

    task: Token
    change: Change

    def examples(self, items: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Make one example per text. A text that the change leaves as it is, such as a single word, is not used."""
        texts = different_texts(items)
        made = []
        for text in texts:
            changed = self.change(text, texts, rng)
            if changed not in {text, ""}:
                is_changed = rng.random() < 1 / 2
                shown = _input(changed if is_changed else text)
                made.append(ask(shown, self.task, 0, shown.length, (YES, NO), YES if is_changed else NO))
        return made


@dataclass(frozen=True, kw_only=True)
class HiddenCharacter:
    """Self-supervised: which character was here? A placeholder takes its place."""

    task: Token
    candidates: tuple[Token, ...]
    share: float  # of all characters. At least one per text

    def examples(self, items: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Hide some characters of every text, and ask for each of them. They are all hidden together."""
        made = []
        for text in different_texts(items):
            places = sorted(rng.sample(range(len(text)), k=max(1, round(self.share * len(text)))))
            whole = _input(text)
            hidden = Input(
                tokens=tuple(
                    replace(one, token=HIDDEN) if place in places else one for place, one in enumerate(whole.tokens)
                )
            )
            made += [
                ask(hidden, self.task, place, place + 1, self.candidates, Token(character=text[place]))
                for place in places
            ]
        return made


@dataclass(frozen=True, kw_only=True)
class MissingSpace:
    """Self-supervised: was there a space after this character? All spaces are removed from the text."""

    task: Token

    def examples(self, items: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Ask about every place where a space was, and as many others, as far as there are."""
        made = []
        for text in different_texts(items):
            words = text.split()
            joined = _input("".join(words))
            ends = [sum(map(len, words[:number])) - 1 for number in range(1, len(words))]
            others = [place for place in range(joined.length - 1) if place not in ends]
            chosen = sorted([*ends, *rng.sample(others, min(len(ends), len(others)))])
            made += [
                ask(joined, self.task, place, place + 1, (YES, NO), YES if place in ends else NO) for place in chosen
            ]
        return made


@dataclass(frozen=True, kw_only=True)
class SameText:
    """Self-supervised: are these two halves of one text? Half of the time, the second one is of another text."""

    task: Token

    def examples(self, items: Sequence[Item], /, *, rng: random.Random) -> list[Example]:
        """Split every text between two words, at random."""
        halves = [
            (" ".join(words[:place]), " ".join(words[place:]))
            for text in different_texts(items)
            if len(words := text.split()) > 1
            for place in [rng.randrange(1, len(words))]
        ]
        made = []
        for first, second in halves:
            others = sorted({other for one, other in halves if other != second and one != first})
            if others:
                same = rng.random() < 1 / 2
                shown = second if same else rng.choice(others)
                text = SegmentInput()([Segment(token=FIRST_HALF, text=first), Segment(token=SECOND_HALF, text=shown)])
                made.append(ask(text, self.task, 0, text.length, (YES, NO), YES if same else NO))
        return made


def different_texts(items: Sequence[Item]) -> list[str]:
    """Return every text once, in the order of the items."""
    return list(dict.fromkeys(segment.text for item in items for segment in item.segments))


def shuffle_characters(text: str, _: Sequence[str], rng: random.Random) -> str:
    """Put all characters in another order, spaces included."""
    return "".join(rng.sample(text, k=len(text)))


def shuffle_words(text: str, _: Sequence[str], rng: random.Random) -> str:
    """Put the words in another order."""
    words = text.split()
    return " ".join(rng.sample(words, k=len(words)))


def shuffle_in_words(text: str, _: Sequence[str], rng: random.Random) -> str:
    """Shuffle the characters of every word. The words stay where they are."""
    return " ".join("".join(rng.sample(word, k=len(word))) for word in text.split())


def reverse_characters(text: str, _: Sequence[str], __: random.Random) -> str:
    """Write the text from back to front."""
    return text[::-1]


def reverse_in_words(text: str, _: Sequence[str], __: random.Random) -> str:
    """Write every word from back to front."""
    return " ".join(word[::-1] for word in text.split())


def random_characters(text: str, texts: Sequence[str], rng: random.Random) -> str:
    """Draw as many characters, each as often as it occurs in all texts."""
    return "".join(rng.choices("".join(texts), k=len(text)))


def random_words(text: str, texts: Sequence[str], rng: random.Random) -> str:
    """Draw as many words, each as often as it occurs in all texts."""
    return " ".join(rng.choices(" ".join(texts).split(), k=len(text.split())))


def add_typo(text: str, texts: Sequence[str], rng: random.Random) -> str:
    """Drop, double or replace one character, or swap it with the next one."""
    place = rng.randrange(len(text))
    before, here, after = text[:place], text[place], text[place + 1 :]
    typos = (after, here * 2 + after, rng.choice("".join(texts)) + after, after[:1] + here + after[1:])
    return before + rng.choice(typos)


def drop_word(text: str, _: Sequence[str], rng: random.Random) -> str:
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
