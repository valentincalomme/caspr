"""Reads what words mean: in a sentence from XL-WSD, and which kind of thing a noun names from WordNet.

Spec: specs/data/meanings.md
"""

import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from xml.etree import ElementTree as ET

from caspr.data.adapters import Adapter, Corpus, Derive, Take, TakeSegment, written_in
from caspr.data.manifest import Files
from caspr.data.records import At, Choice, Language
from caspr.data.sources import ListSource, Raw
from caspr.data.wordnet import read_wordnet

IN_SENTENCES: tuple[Language, ...] = ("en", "nl", "fr", "de", "es", "zh", "ja")
UNSPACED: tuple[Language, ...] = ("zh", "ja")
NOUNS: tuple[Language, ...] = ("en", "nl")


def word_senses(file: Files, *, language: Language) -> Corpus:
    """Sentences in which some words have a meaning: the concept in BabelNet that they stand for there."""
    return Corpus(
        name="xl_wsd",
        open=lambda: ListSource(list(_sentences(file("xl_wsd"), language))),
        adapter=Adapter(
            segments=(TakeSegment(key="text", into="text"),),
            labels=(Derive(into="meaning", function=_meanings), written_in(language)),
            clean=lambda text: text,  # the places are already counted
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


def _sentences(archive: Path, language: Language) -> Iterator[Raw]:
    """Give every sentence with the places of the words that are asked about, and the concepts they stand for."""
    with zipfile.ZipFile(archive) as opened:
        for part in ("dev", "test"):
            start = f"xl-wsd/evaluation_datasets/{part}-{language}/{part}-{language}"
            lines = opened.read(f"{start}.gold.key.txt").decode("utf-8").splitlines()
            concepts = {word: right for word, *right in map(str.split, lines)}
            corpus = ET.fromstring(opened.read(f"{start}.data.xml"))  # noqa: S314, its checksum is known
            for sentence in corpus.iter("sentence"):
                yield _joined(sentence, concepts, between="" if language in UNSPACED else " ")


def _joined(sentence: ET.Element, concepts: Mapping[str, list[str]], *, between: str) -> Raw:
    """Make a text of the words. A name of several words is written with underscores."""
    text = ""
    asked: list[tuple[list[str], int, int]] = []
    for word in sentence:
        text += between if text else ""
        start = len(text)
        text += (word.text or "").replace("_", " ")
        if word.tag == "instance":
            asked.append((concepts[word.attrib["id"]], start, len(text)))
    return {"text": text, "asked": asked}


def _meanings(raw: Raw) -> Iterator[tuple[Choice, At]]:
    asked = raw["asked"]
    for concepts, start, end in asked if isinstance(asked, list) else ():
        if len(concepts) == 1:
            yield Choice(concepts[0]), At(0, start, end)


def _nouns(file: Files, language: Language) -> list[Raw]:
    """Only the English wordnet says of which kind a concept is. The concepts are the same in Dutch."""
    kinds = read_wordnet(file("wordnet-en")).kinds
    return [
        {"noun": noun, "kind": kinds.get(meanings[0].concept)}
        for noun, meanings in read_wordnet(file(f"wordnet-{language}")).nouns.items()
        if len({meaning.concept for meaning in meanings}) == 1
    ]
