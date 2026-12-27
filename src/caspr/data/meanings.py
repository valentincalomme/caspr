"""Reads what words mean: in a sentence from XL-WSD, and which kind of thing a noun names from WordNet.

Spec: specs/data/meanings.md
"""

from collections.abc import Iterator

from caspr.data.adapters import Adapter, Corpus, Derive, Take, TakeSegment, UnusableError, written_in
from caspr.data.manifest import Files
from caspr.data.records import At, Choice, Language
from caspr.data.sources import ListSource, Raw, table_source
from caspr.data.wordnet import read_wordnet

IN_SENTENCES: tuple[Language, ...] = ("fr", "de", "es")
NOUNS: tuple[Language, ...] = ("en", "nl")
MARK = "<WSD>"  # stands before and after the word that is asked about


def word_senses(file: Files, *, language: Language) -> Corpus:
    """Sentences with one word that is marked, and the concept in BabelNet that it stands for there."""
    return Corpus(
        name="xl_wsd",
        open=lambda: ListSource([line for line in _lines(file) if line["language"] == language]),
        adapter=Adapter(
            segments=(TakeSegment(key="sentence", into="text"),),
            labels=(Derive(into="meaning", function=_meaning), written_in(language)),
            clean=lambda text: text.replace(MARK, ""),
        ),
    )


def noun_kinds(file: Files, *, language: Language) -> Corpus:
    """Nouns with one meaning, and which of 26 kinds that is, such as an animal, a food or a time."""
    return Corpus(
        name="wordnet",
        open=lambda: ListSource(_nouns(file, language)),
        adapter=Adapter(
            segments=(TakeSegment(key="noun", into="word"),),
            labels=(Take(key="kind", into="kind"), written_in(language)),
        ),
    )


def _lines(file: Files) -> Iterator[Raw]:
    source = table_source(file("xl_wsd"))
    yield from (source[position] for position in range(len(source)))


def _meaning(raw: Raw) -> Iterator[tuple[Choice, At]]:
    parts = str(raw["sentence"]).split(MARK)
    if len(parts) != 3 or not parts[1]:  # noqa: PLR2004, before, in and after the marks
        reason = "not one marked word"
        raise UnusableError(reason)
    before, word, _ = parts
    yield Choice(str(raw["senseid"])), At(0, len(before), len(before) + len(word))


def _nouns(file: Files, language: Language) -> list[Raw]:
    """Only the English wordnet says of which kind a concept is. The concepts are the same in Dutch."""
    kinds = read_wordnet(file("wordnet-en")).kinds
    return [
        {"noun": noun, "kind": kinds.get(meanings[0].concept)}
        for noun, meanings in read_wordnet(file(f"wordnet-{language}")).nouns.items()
        if len({meaning.concept for meaning in meanings}) == 1
    ]
