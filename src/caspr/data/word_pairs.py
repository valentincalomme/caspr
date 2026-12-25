"""Makes yes/no tasks about two words, such as whether one is a translation of the other.

Spec: specs/data/word_pairs.md
"""

import random
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from caspr.core.requests import Example, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.data.segments import InputBuilder, Segment

FIRST, SECOND = Token.of("segment:first"), Token.of("segment:second")
YES, NO = Token.of("answer:yes"), Token.of("answer:no")

# What the second word is to the first. "distant" shares a broader concept, but not directly
type Link = Literal["same", "broader", "narrower", "sibling", "distant", "none"]
type Reason = Literal["it belongs to two splits"]


@dataclass(frozen=True, kw_only=True)
class Word:
    """A word of a language, and what it means."""

    text: str
    language: str
    concept: str


class Lexicon:
    """Words, and which concepts are broader than others."""

    def __init__(
        self, *, words: Sequence[Word], broader: Mapping[str, Sequence[str]], left_out: Sequence[str] = ()
    ) -> None:
        """Refuse a text that means two things. Words that were left out for that reason are only kept to report."""
        self.words = tuple(words)
        self.left_out = tuple(left_out)
        self._broader = broader
        self._broad = {concept for above in broader.values() for concept in above}
        self._narrower: defaultdict[str, set[str]] = defaultdict(set)
        for concept, above in broader.items():
            for one in above:
                self._narrower[one].add(concept)
        self._words_of: defaultdict[str, list[Word]] = defaultdict(list)
        for word in words:
            self._words_of[word.concept].append(word)
        self._found: dict[str, set[str]] = {}  # everything broader, once it was asked for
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

    def related(self, first: Word) -> Iterator[tuple[Word, Link]]:
        """Find every other word with a link that is not distant or none, without looking at all words."""
        above, below = set(self._broader.get(first.concept, ())), self._all(first.concept, self._narrower)
        siblings = {concept for one in above for concept in self._narrower[one]}
        for concept in sorted({first.concept} | self._all_broader(first.concept) | below | siblings):
            for second in self._words_of.get(concept, ()):
                if second != first:
                    yield second, self.link(first, second)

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

    def is_broad(self, concept: str) -> bool:
        """Say whether something narrower is known."""
        return concept in self._broad

    def _all_broader(self, concept: str) -> set[str]:
        if concept not in self._found:
            self._found[concept] = self._all(concept, self._broader)
        return self._found[concept]

    @staticmethod
    def _all(concept: str, links: Mapping[str, Collection[str]]) -> set[str]:
        found: set[str] = set()
        waiting = [concept]
        while waiting:
            new = set(links.get(waiting.pop(), ())) - found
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

    def fits(self, first: Word, second: Word) -> bool:
        """Say whether the task can be asked about these two."""
        return not self.between_languages or first.language != second.language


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


type Found = tuple[Word, Word, Link]


@dataclass(frozen=True, kw_only=True)
class PairExamples:
    """The examples per split, and how many pairs with a yes or a hard no were left out for which reason."""

    splits: Mapping[str, tuple[Example, ...]]
    left_out: Counter[Reason]
    words_left_out: int  # before there were any pairs

    def report(self) -> str:
        """Count what is there and what is not."""
        counts = [f"{split} {len(examples)}" for split, examples in sorted(self.splits.items())]
        counts += [f"left out because {reason}: {count}" for reason, count in self.left_out.items()]
        return ", ".join([*counts, f"words left out: {self.words_left_out}"])


@dataclass(frozen=True, kw_only=True)
class PairMaker:
    """Turns a lexicon into examples of a relation. Nothing is limited, unless `at_most` says so."""

    build: InputBuilder
    split_of: Callable[[str], str]
    others_per_yes: int
    seed: int
    at_most: int | None = None  # yes answers per split, and then no more hard noes than yes answers

    def examples(self, lexicon: Lexicon, relation: Relation) -> PairExamples:
        """Ask about every pair with a yes or a hard no, and about some of the others."""
        left_out: Counter[Reason] = Counter()
        kept: defaultdict[str, list[Found]] = defaultdict(list)
        for first, second, link in _telling(lexicon, relation):
            split = self._split(lexicon, first, second)
            if split is None:
                left_out["it belongs to two splits"] += 1
            else:
                kept[split].append((first, second, link))
        splits = {}
        for split, pairs in kept.items():
            rng = random.Random(f"{self.seed}/{relation.task}/{split}")  # noqa: S311, this is not about security
            some = pairs if self.at_most is None else _limited(pairs, relation, at_most=self.at_most, rng=rng)
            wanted = self.others_per_yes * sum(link in relation.yes for _, _, link in some)
            chosen = sorted([*some, *self._others(lexicon, relation, split, wanted, rng)], key=_texts)
            splits[split] = tuple(self._example(*pair, relation) for pair in chosen)
        return PairExamples(splits=splits, left_out=left_out, words_left_out=len(lexicon.left_out))

    def _split(self, lexicon: Lexicon, first: Word, second: Word) -> str | None:
        """Return the split of a pair, if it has one."""
        splits = {self.split_of(concept) for concept in lexicon.deciding(first, second)}
        return splits.pop() if len(splits) == 1 else None

    def _others(self, lexicon: Lexicon, relation: Relation, split: str, wanted: int, rng: random.Random) -> list[Found]:
        """Draw pairs with an easy no. With a long list there are far too many to look at all of them."""
        near = [w for w in lexicon.words if lexicon.is_broad(w.concept) or self.split_of(w.concept) == split]
        found: dict[tuple[str, str], Found] = {}
        every = range(len(near) ** 2)
        for number in rng.sample(every, min(len(every), 1000 + 100 * wanted)):
            if len(found) == wanted:
                break
            first, second = near[number // len(near)], near[number % len(near)]
            link = lexicon.link(first, second)
            if (
                first.text != second.text
                and relation.fits(first, second)
                and link not in relation.yes | relation.hard | relation.unclear
                and self._split(lexicon, first, second) == split
            ):
                found[first.text, second.text] = (first, second, link)
        return list(found.values())

    def _example(self, first: Word, second: Word, link: Link, relation: Relation) -> Example:
        text = self.build([Segment(token=FIRST, text=first.text), Segment(token=SECOND, text=second.text)])
        placed = PlacedToken(token=relation.task, start=0, end=text.length)
        request = Request(input=text, task=placed, candidates=(YES, NO))
        return Example(request=request, answer=YES if link in relation.yes else NO)


def _telling(lexicon: Lexicon, relation: Relation) -> Iterator[Found]:
    """Every two words with a yes or a hard no, in both orders. Two pairs with the same texts are one."""
    seen: set[tuple[str, str]] = set()
    for first in sorted(lexicon.words, key=lambda word: (word.text, word.language)):
        for second, link in lexicon.related(first):
            texts = first.text, second.text
            if link in relation.yes | relation.hard and relation.fits(first, second) and texts not in seen:
                seen.add(texts)
                yield first, second, link


def _limited(pairs: Sequence[Found], relation: Relation, *, at_most: int, rng: random.Random) -> list[Found]:
    """Draw some of the yes answers, and as many hard noes."""
    yes = [pair for pair in pairs if pair[2] in relation.yes]
    hard = [pair for pair in pairs if pair[2] not in relation.yes]
    some = rng.sample(yes, min(len(yes), at_most))
    return some + rng.sample(hard, min(len(hard), len(some)))


def _texts(pair: Found) -> tuple[str, str]:
    return pair[0].text, pair[1].text
