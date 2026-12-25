"""Makes yes/no tasks about two words, such as whether one is a translation of the other.

Spec: specs/data/word_pairs.md
"""

import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations
from typing import Literal

from caspr.core.requests import Example, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.data.segments import InputBuilder, Segment

FIRST, SECOND = Token.of("segment:first"), Token.of("segment:second")
YES, NO = Token.of("answer:yes"), Token.of("answer:no")

# What the second word is to the first. "distant" shares a broader concept, but not directly
type Link = Literal["same", "broader", "narrower", "sibling", "distant", "none"]
type Reason = Literal["the answer is not clear", "it belongs to two splits"]


@dataclass(frozen=True, kw_only=True)
class Word:
    """A word of a language, and what it means."""

    text: str
    language: str
    concept: str


class Lexicon:
    """Words, and which concepts are broader than others."""

    def __init__(self, *, words: Sequence[Word], broader: Mapping[str, Sequence[str]]) -> None:
        """Refuse a text that means two things."""
        self.words = tuple(words)
        self._broader = broader
        self._broad = {concept for above in broader.values() for concept in above}
        concepts: dict[str, str] = {}
        for word in words:
            if concepts.setdefault(word.text, word.concept) != word.concept:
                msg = f"'{word.text}' means both '{concepts[word.text]}' and '{word.concept}'"
                raise ValueError(msg)

    def link(self, first: Word, second: Word) -> Link:
        """Say what the second word is to the first."""
        one, other = first.concept, second.concept
        above_one, above_other = self._all_broader(one), self._all_broader(other)
        links: dict[Link, bool] = {
            "same": one == other,
            "broader": other in above_one,
            "narrower": one in above_other,
            "sibling": not set(self._broader.get(one, ())).isdisjoint(self._broader.get(other, ())),
            "distant": not above_one.isdisjoint(above_other),
        }
        return next((link for link, holds in links.items() if holds), "none")

    def deciding(self, first: Word, second: Word) -> set[str]:
        """Return the concepts that decide in which split a pair belongs. Broad ones may be in every split."""
        match self.link(first, second):
            case "broader":
                return {first.concept}
            case "narrower":
                return {second.concept}
            case _:
                both = {first.concept, second.concept}
                return both - self._broad or both

    def _all_broader(self, concept: str) -> set[str]:
        found: set[str] = set()
        waiting = [concept]
        while waiting:
            new = set(self._broader.get(waiting.pop(), ())) - found
            found |= new
            waiting.extend(new)
        return found


@dataclass(frozen=True, kw_only=True)
class Relation:
    """What is asked about two words, and for which links the answer is yes. Every other link is a no."""

    task: Token
    yes: frozenset[Link]
    hard: frozenset[Link]
    unclear: frozenset[Link] = frozenset()
    between_languages: bool = False
    given_away_by: frozenset[Token]


IS_A, MEANS = Token.of("role:is_a"), Token.of("role:means")
TRANSLATION = Relation(
    task=Token.of("task:translation"),
    yes=frozenset({"same"}),
    hard=frozenset({"sibling"}),
    between_languages=True,
    given_away_by=frozenset({MEANS}),
)
SAME_KIND = Relation(
    task=Token.of("task:same_kind"),
    yes=frozenset({"same", "sibling"}),
    hard=frozenset({"broader", "narrower"}),
    unclear=frozenset({"distant"}),
    given_away_by=frozenset({IS_A}),
)
KIND_OF = Relation(
    task=Token.of("task:is_a"),
    yes=frozenset({"broader"}),
    hard=frozenset({"narrower"}),
    given_away_by=frozenset({IS_A}),
)


@dataclass(frozen=True, kw_only=True)
class PairExamples:
    """The examples per split, and how many pairs were left out for which reason."""

    splits: Mapping[str, tuple[Example, ...]]
    left_out: Counter[Reason]


@dataclass(frozen=True, kw_only=True)
class PairMaker:
    """Turns a lexicon into examples of a relation."""

    build: InputBuilder
    split_of: Callable[[str], str]
    others_per_yes: int
    seed: int

    def examples(self, lexicon: Lexicon, relation: Relation) -> PairExamples:
        """Ask about every pair with a yes or a hard no, and about some of the others."""
        left_out: Counter[Reason] = Counter()
        kept: defaultdict[str, list[tuple[Word, Word, Link]]] = defaultdict(list)
        for first, second in _pairs(lexicon, relation):
            link = lexicon.link(first, second)
            splits_of_pair = {self.split_of(concept) for concept in lexicon.deciding(first, second)}
            if link in relation.unclear:
                left_out["the answer is not clear"] += 1
            elif len(splits_of_pair) > 1:
                left_out["it belongs to two splits"] += 1
            else:
                kept[splits_of_pair.pop()].append((first, second, link))
        splits = {split: tuple(self._choose(split, pairs, relation)) for split, pairs in kept.items()}
        return PairExamples(splits=splits, left_out=left_out)

    def _choose(self, split: str, pairs: Sequence[tuple[Word, Word, Link]], relation: Relation) -> Iterator[Example]:
        others = [pair for pair in pairs if pair[2] not in relation.yes | relation.hard]
        wanted = self.others_per_yes * sum(link in relation.yes for _, _, link in pairs)
        order = random.Random(f"{self.seed}/{relation.task}/{split}")  # noqa: S311, this is not about security
        chosen = set(order.sample(others, min(wanted, len(others))))
        for pair in pairs:
            first, second, link = pair
            if link in relation.yes | relation.hard or pair in chosen:
                yield self._example(first, second, relation.task, YES if link in relation.yes else NO)

    def _example(self, first: Word, second: Word, task: Token, answer: Token) -> Example:
        text = self.build([Segment(token=FIRST, text=first.text), Segment(token=SECOND, text=second.text)])
        placed = PlacedToken(token=task, start=0, end=text.length)
        return Example(request=Request(input=text, task=placed, candidates=(YES, NO)), answer=answer)


def _pairs(lexicon: Lexicon, relation: Relation) -> Iterator[tuple[Word, Word]]:
    """Every two words in both orders. Two pairs with the same texts are one."""
    words = sorted(lexicon.words, key=lambda word: (word.text, word.language))
    seen: set[tuple[str, str]] = set()
    for first, second in permutations(words, 2):
        texts = first.text, second.text
        if texts not in seen and not (relation.between_languages and first.language == second.language):
            seen.add(texts)
            yield first, second
