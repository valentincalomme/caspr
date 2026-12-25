"""Chooses common English nouns, one meaning for each, and Dutch words for the same meanings.

Spec: specs/data/lexicon.md
"""

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import cache

from caspr.data.word_pairs import Lexicon, Word
from caspr.data.wordnet import Meaning, Wordnet

TOP = 5  # concepts with fewer steps above them, such as "object" and "act", say too little
ONE_WORD = re.compile(r"[^\W\d_]{2,}")

type Choose = Callable[[Sequence[Meaning]], Meaning | None]
type Translate = Callable[[str, str], Collection[str]]  # from an English word and its concept


def most_common(meanings: Sequence[Meaning]) -> Meaning | None:
    """Take the meaning that was counted most often, and the one listed first if there are several."""
    return max(meanings, key=lambda meaning: meaning.count)


def only(meanings: Sequence[Meaning]) -> Meaning | None:
    """Take a word only if it has a single meaning."""
    return meanings[0] if len(meanings) == 1 else None


def by_word(translations: Mapping[str, Collection[str]]) -> Translate:
    """Translate the word itself, whatever it means."""
    return lambda noun, _: translations.get(noun, ())


def by_concept(words: Mapping[str, Collection[str]]) -> Translate:
    """Take the words for the same concept."""
    return lambda _, concept: words.get(concept, ())


def choose_words(
    english: Wordnet,
    *,
    count: int,
    choose: Choose,
    translate: Sequence[Translate],
) -> Lexicon:
    """Take the most common English nouns, with the Dutch words of the first source that has any.

    Dutch words that are written like an English one with another meaning are left out.
    """
    depth = _depth(english.broader)
    meanings = {
        noun: meaning
        for noun, several in english.nouns.items()
        if ONE_WORD.fullmatch(noun) and (meaning := choose(several)) and depth(meaning.concept) >= TOP
    }
    nouns = sorted(meanings, key=lambda noun: (-meanings[noun].count, noun))[:count]
    concepts = {noun: meanings[noun].concept for noun in nouns}
    dutch: dict[str, str] = {}
    for noun, concept in concepts.items():  # the most common first, and that one decides what a Dutch word means
        found = ([word for word in source(noun, concept) if ONE_WORD.fullmatch(word)] for source in translate)
        for word in next(filter(None, found), []):
            dutch.setdefault(word, concept)
    left_out = tuple(sorted(word for word in dutch if concepts.get(word, dutch[word]) != dutch[word]))
    words = [Word(text=noun, language="english", concept=concept) for noun, concept in concepts.items()]
    words += [
        Word(text=word, language="dutch", concept=concept) for word, concept in dutch.items() if word not in left_out
    ]
    listed = set(concepts.values())
    broader = {concept: _nearest(concept, english.broader, listed) for concept in listed}
    return Lexicon(words=words, broader=broader, left_out=left_out)


def _depth(broader: Mapping[str, Sequence[str]]) -> Callable[[str], int]:
    """Count the steps to the top, along the longest way."""

    @cache
    def depth(concept: str) -> int:
        return max((depth(above) + 1 for above in broader.get(concept, ())), default=0)

    return depth


def _nearest(concept: str, broader: Mapping[str, Sequence[str]], listed: set[str]) -> tuple[str, ...]:
    """Return the nearest broader concepts that have a word, skipping the ones in between that have none."""
    found: set[str] = set()
    waiting, seen = [concept], {concept}
    while waiting:
        for above in broader.get(waiting.pop(), ()):
            if above in listed:
                found.add(above)
            elif above not in seen:
                seen.add(above)
                waiting.append(above)
    return tuple(sorted(found))
