"""Reads nouns from the Open Multilingual Wordnet: what they mean, and which meanings are broader."""

import tarfile
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET


@dataclass(frozen=True, kw_only=True)
class Meaning:
    """A concept that a word can stand for, and how often it did in the texts that WordNet counted."""

    concept: str
    count: int


@dataclass(frozen=True, kw_only=True)
class Wordnet:
    """The nouns of one language. Concepts have the same names in every language."""

    nouns: Mapping[str, tuple[Meaning, ...]]
    broader: Mapping[str, tuple[str, ...]]
    kinds: Mapping[str, str] = field(
        default_factory=dict
    )  # such as "animal". WordNet has 26 of them, and every concept is in one

    def words(self) -> dict[str, set[str]]:
        """Return the nouns of every concept."""
        found: defaultdict[str, set[str]] = defaultdict(set)
        for noun, meanings in self.nouns.items():
            for meaning in meanings:
                found[meaning.concept].add(noun)
        return dict(found)


def read_wordnet(path: Path) -> Wordnet:
    """Read one language from the archive as it was downloaded. Only the English one has `broader` and `kinds`."""
    nouns: dict[str, tuple[Meaning, ...]] = {}
    broader: dict[str, tuple[str, ...]] = {}
    kinds: dict[str, str] = {}
    for element in _elements(path):
        if element.tag == "LexicalEntry":
            lemma = element.find("Lemma")
            if lemma is not None and lemma.get("partOfSpeech") == "n":
                text = str(lemma.get("writtenForm")).lower()
                nouns[text] = nouns.get(text, ()) + tuple(
                    Meaning(concept=_concept(sense.get("synset")), count=int(sense.findtext("Count") or 0))
                    for sense in element.findall("Sense")
                )
            continue
        concept = _concept(element.get("id"))
        part_of_speech, _, kind = str(element.get("lexfile")).partition(".")
        if part_of_speech == "noun":
            kinds[concept] = kind.lower()
        if above := [link for link in element.findall("SynsetRelation") if link.get("relType") == "hypernym"]:
            broader[concept] = tuple(_concept(link.get("target")) for link in above)
    return Wordnet(nouns=nouns, broader=broader, kinds=kinds)


def _elements(path: Path) -> Iterator[ET.Element]:
    """Go through the only XML file in the archive, and forget every part after use."""
    with tarfile.open(path) as archive:
        name = next(name for name in archive.getnames() if name.endswith(".xml"))
        # The checksum of the archive is in the manifest, so this is the file that we looked at
        for _, element in ET.iterparse(archive.extractfile(name)):  # ty: ignore[invalid-argument-type]  # noqa: S314
            if element.tag in {"LexicalEntry", "Synset"}:
                yield element
                element.clear()


def _concept(name: str | None) -> str:
    """Leave out the language: `omw-nl-02084071-n` is the same concept as `omw-en-02084071-n`."""
    return "-".join(str(name).split("-")[-2:])
