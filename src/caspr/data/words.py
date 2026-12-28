"""Puts a span on every word of a text, and says what the word means if that is certain.

Spec: specs/data/words.md
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from caspr.core.requests import Input, PlacedToken
from caspr.core.tokens import Token
from caspr.data.features import DeclaredFeatures, FeatureSource
from caspr.data.manifest import Files
from caspr.data.records import LANGUAGES, SPACED, Language
from caspr.data.segments import HIDDEN
from caspr.data.treebanks import sentences
from caspr.data.wordnet import Wordnet, read_wordnet

SPAN = Token(segment="word")
WRITTEN = re.compile(SPACED)
ANY_LETTER = "x"  # what a hidden character is read as, so that a hidden space looks like a hidden letter
WITH_MEANING = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV"})  # the classes that WordNet has words of
READ_IN: tuple[Language, ...] = ("en", "nl")

type Finding = Literal[
    "one meaning",
    "several meanings",
    "not surely a base form",
    "not listed",
    "partly hidden",
    "unknown language",
]


@dataclass(frozen=True, kw_only=True)
class FoundWord:
    """A word in an input, and where it is. It has no text if a character of it is hidden."""

    segment: int
    start: int
    end: int
    text: str | None
    language: str | None  # as the model is told, such as "dutch"


def find_words(text: Input) -> Iterator[FoundWord]:
    """Go through the words of every segment, as the model sees them."""
    shown: defaultdict[int, dict[int, str]] = defaultdict(dict)
    hidden: set[tuple[int, int]] = set()
    languages: defaultdict[int, set[str]] = defaultdict(set)
    for placed in text.tokens:
        if placed.segment is None:
            continue
        if placed.token.key == "character":
            shown[placed.segment][placed.start] = placed.token.value
        elif placed.token == HIDDEN:
            shown[placed.segment][placed.start] = ANY_LETTER
            hidden.add((placed.segment, placed.start))
        else:
            told = (feature.token for feature, _ in placed.token.features if feature.token.key == "language")
            languages[placed.segment] |= {token.value for token in told}
    for segment, characters in shown.items():
        written = "".join(characters.get(place, " ") for place in range(max(characters) + 1))
        [language] = languages[segment] if len(languages[segment]) == 1 else [None]
        for found in WRITTEN.finditer(written):
            covered = any((segment, place) in hidden for place in range(*found.span()))
            yield FoundWord(
                segment=segment,
                start=found.start(),
                end=found.end(),
                text=None if covered else found.group().lower(),
                language=language,
            )


@dataclass(frozen=True, kw_only=True)
class Meanings:
    """The concepts that are listed for the words of one language, and the words that are surely a base form."""

    concepts: Mapping[str, frozenset[str]]
    base_forms: frozenset[str]

    def find(self, word: str) -> Finding:
        """Say whether the meaning of a word is certain, and why not."""
        listed = len(self.concepts.get(word, ()))
        if not listed:
            return "not listed"
        if word not in self.base_forms:
            return "not surely a base form"
        return "one meaning" if listed == 1 else "several meanings"


def read_meanings(file: Files, wordnets: Mapping[Language, Wordnet]) -> dict[str, Meanings]:
    """Take the concepts from the wordnets, and the base forms from the treebanks. By language, such as "dutch"."""
    return {
        LANGUAGES[language]: Meanings(concepts=wordnet.concepts, base_forms=base_forms(file, language))
        for language, wordnet in wordnets.items()
    }


def base_forms(file: Files, language: Language) -> frozenset[str]:
    """Return the words that a treebank has only as the base form of a class with a meaning."""
    seen: defaultdict[str, set[bool]] = defaultdict(set)
    for raw in sentences(file, language):
        words = raw["words"]
        for _, form, lemma, kind, *_ in words if isinstance(words, list) else ():
            # Alpino writes the parts of a word with an underscore in between, as in "voet_bal"
            seen[form.lower()].add(kind in WITH_MEANING and form.lower() == lemma.lower().replace("_", ""))
    return frozenset(word for word, always in seen.items() if always == {True})


def word_features(meanings: Mapping[str, Meanings]) -> DeclaredFeatures:
    """Say what every word with a certain meaning means. A word is written as `dutch:hond` here."""
    return DeclaredFeatures(
        {
            Token(f"{language}:{word}"): {"means": f"concept:{next(iter(concepts))}"}
            for language, known in meanings.items()
            for word, concepts in known.concepts.items()
            if known.find(word) == "one meaning"
        }
    )


def concept_features(words: DeclaredFeatures, wordnet: Wordnet) -> DeclaredFeatures:
    """Say what the concepts of these words are a kind of: everything above them."""
    concepts = {feature.token for features in words.table.values() for feature, _ in features}
    above = {concept: _all_above(concept.value, wordnet) for concept in concepts}
    return DeclaredFeatures(
        {concept: {"is_a": [f"concept:{one}" for one in sorted(found)]} for concept, found in above.items() if found}
    )


def _all_above(concept: str, wordnet: Wordnet) -> set[str]:
    found: set[str] = set()
    waiting = [concept]
    while waiting:
        one = waiting.pop()
        new = {*wordnet.broader.get(one, ()), *wordnet.instance_of.get(one, ())} - found
        found |= new
        waiting.extend(new)
    return found


@dataclass(frozen=True, kw_only=True)
class WordSpans:
    """Places `segment:word` on every word of an input, with what the source knows about the word in its language.

    The meanings are only for the report. Without them, all spans are bare.
    """

    known: FeatureSource
    meanings: Mapping[str, Meanings] = field(default_factory=dict)

    def __call__(self, text: Input, /) -> Input:
        """Add the spans. Everything that was there stays."""
        spans = (
            PlacedToken(token=self._span(word), segment=word.segment, start=word.start, end=word.end)
            for word in find_words(text)
        )
        return replace(text, tokens=(*text.tokens, *spans))

    def report(self, inputs: Iterable[Input], /) -> str:
        """Count the words with a certain meaning, and why the others have none."""
        found = Counter(self._find(word) for text in inputs for word in find_words(text))
        why = "".join(f", {finding} {count}" for finding, count in sorted(found.items())) if self.meanings else ""
        return f"words: {found.total()}{why}"

    def _span(self, word: FoundWord) -> Token:
        if word.text is None or word.language is None:
            return SPAN
        return SPAN.with_features(self.known.features(Token(f"{word.language}:{word.text}")))

    def _find(self, word: FoundWord) -> Finding:
        if word.text is None:
            return "partly hidden"
        if word.language is None or word.language not in self.meanings:
            return "unknown language"
        return self.meanings[word.language].find(word.text)


def bare_spans() -> WordSpans:
    """Say nothing about any word."""
    return WordSpans(known=DeclaredFeatures({}))


def read_words(file: Files) -> tuple[dict[str, Meanings], Wordnet]:
    """Read the resources of every language. Only the English wordnet says what is above a concept."""
    wordnets = {language: read_wordnet(file(f"wordnet-{language}")) for language in READ_IN}
    return read_meanings(file, wordnets), wordnets["en"]
