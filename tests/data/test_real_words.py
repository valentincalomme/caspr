"""Tests of reading Wordnet and ConceptNet, and of choosing words from them. The files are made up, but look real."""

import gzip
import io
import tarfile
from itertools import pairwise
from pathlib import Path

import pytest

from caspr.data.conceptnet import read_translations
from caspr.data.lexicon import by_concept, by_word, choose_words, most_common, only
from caspr.data.wordnet import Meaning, Wordnet, read_wordnet

# Every concept with the one above it. The first six say too little to be used
CHAIN = ["entity", "physical", "object", "whole", "living", "organism", "animal", "mammal"]
ABOVE: dict[str, tuple[str, ...]] = {concept: (above,) for above, concept in pairwise(CHAIN)}
ABOVE |= {"dog": ("mammal", "pet"), "pet": ("mammal",), "cat": ("mammal",), "hotdog": ("organism",)}


def entry(noun: str, *meanings: tuple[str, int], kind: str = "n", language: str = "en") -> str:
    """A word as Wordnet writes it."""
    senses = "".join(
        f'<Sense id="x" synset="omw-{language}-{concept}-n"><Count>{count}</Count></Sense>'
        if count
        else f'<Sense id="x" synset="omw-{language}-{concept}-n" />'
        for concept, count in meanings
    )
    return f'<LexicalEntry id="x"><Lemma writtenForm="{noun}" partOfSpeech="{kind}" />{senses}</LexicalEntry>'


def archive(folder: Path, *parts: str) -> Path:
    """Pack it like the real one, next to a file that has to be skipped."""
    path = folder / "wordnet.tar.xz"
    with tarfile.open(path, "w:xz") as packed:
        for name, text in (("omw/LICENSE", "free"), ("omw/omw.xml", f"<Lexicon>{''.join(parts)}</Lexicon>")):
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            packed.addfile(info, io.BytesIO(text.encode()))
    return path


@pytest.mark.spec("WORDNET-1", "WORDNET-2", "WORDNET-3")
def test_nouns_and_what_is_broader_are_read(tmp_path: Path) -> None:
    """Verbs are skipped, and "Dog" and "dog" are one text."""
    broader = '<SynsetRelation target="omw-en-animal-n" relType="hypernym" />'
    narrower = '<SynsetRelation target="omw-en-poodle-n" relType="hyponym" />'
    path = archive(
        tmp_path,
        entry("dog", ("dog", 42), ("hotdog", 0)),
        entry("Dog", ("name", 1)),
        entry("dog", ("follow", 5), kind="v"),
        f'<Synset id="omw-en-dog-n">{broader}{narrower}</Synset><Synset id="omw-en-poodle-n">{narrower}</Synset>',
    )
    found = read_wordnet(path)
    meanings = [("dog-n", 42), ("hotdog-n", 0), ("name-n", 1)]
    assert found.nouns == {"dog": tuple(Meaning(concept=concept, count=count) for concept, count in meanings)}
    assert found.broader == {"dog-n": ("animal-n",)}


@pytest.mark.spec("WORDNET-4")
def test_a_concept_has_the_same_name_in_every_language(tmp_path: Path) -> None:
    """So Dutch words can be found by an English concept."""
    path = archive(tmp_path, entry("hond", ("dog", 0), language="nl"), entry("joekel", ("dog", 0), language="nl"))
    assert read_wordnet(path).words() == {"dog-n": {"hond", "joekel"}}


def links(folder: Path, *lines: str) -> Path:
    """ConceptNet, with only these links."""
    path = folder / "conceptnet.csv.gz"
    text = "".join(f"/a/x\t{line.replace(' ', chr(9))}\t{{}}\n" for line in lines)
    path.write_bytes(gzip.compress(text.encode()))
    return path


@pytest.mark.spec("CONCEPTNET-1", "CONCEPTNET-2")
def test_translations_are_found_in_both_directions(tmp_path: Path) -> None:
    """Other links, other languages and verbs are left out."""
    path = links(
        tmp_path,
        "/r/Synonym /c/en/dog/n /c/nl/hond",
        "/r/Synonym /c/nl/roomijs/n /c/en/ice_cream",
        "/r/Synonym /c/en/dog/v /c/nl/volgen",
        "/r/Synonym /c/en/dog /c/nl/volgen/v",
        "/r/Synonym /c/en/dog/n /c/en/hound/n",
        "/r/Synonym /c/en/dog/n /c/fr/chien",
        "/r/IsA /c/nl/hond /c/en/building",
    )
    assert read_translations(path, source="en", target="nl") == {"dog": {"hond"}, "ice cream": {"roomijs"}}


@pytest.mark.spec("CONCEPTNET-3")
def test_the_large_file_is_read_once(tmp_path: Path) -> None:
    """What was found is kept per pair of languages. Without the large file, it is still there."""
    path = links(tmp_path, "/r/Synonym /c/en/dog /c/nl/hond", "/r/Synonym /c/en/dog /c/fr/chien")
    first = read_translations(path, source="en", target="nl")
    assert read_translations(path, source="en", target="fr") == {"dog": {"chien"}}
    path.unlink()
    assert read_translations(path, source="en", target="nl") == first == {"dog": {"hond"}}


def english(**nouns: list[tuple[str, int]]) -> Wordnet:
    """Nouns with their meanings, under the chain above."""
    meanings = {
        noun: tuple(Meaning(concept=concept, count=count) for concept, count in several)
        for noun, several in nouns.items()
    }
    return Wordnet(nouns=meanings, broader=ABOVE)


NOUNS = english(
    dog=[("hotdog", 1), ("dog", 42)],
    cat=[("cat", 18)],
    animal=[("animal", 67)],
    object=[("object", 99)],
    x=[("cat", 9)],
)


@pytest.mark.spec("LEXICON-1", "LEXICON-2", "LEXICON-4")
def test_the_most_common_nouns_are_chosen() -> None:
    """Too broad words and single letters don't count. What is broader skips concepts without a word."""
    lexicon = choose_words(NOUNS, count=3, choose=most_common, translate=[]).lexicon
    assert [(word.text, word.concept) for word in lexicon.words] == [
        ("animal", "animal"),
        ("dog", "dog"),
        ("cat", "cat"),
    ]
    animal, dog, cat = lexicon.words
    assert (lexicon.link(dog, animal), lexicon.link(dog, cat)) == ("broader", "sibling")
    assert len(choose_words(NOUNS, count=2, choose=most_common, translate=[]).lexicon.words) == 2


@pytest.mark.spec("LEXICON-3")
def test_words_with_several_meanings_can_be_left_out() -> None:
    """Then there is no dog."""
    lexicon = choose_words(NOUNS, count=9, choose=only, translate=[]).lexicon
    assert {word.text for word in lexicon.words} == {"animal", "cat"}


@pytest.mark.spec("LEXICON-5")
def test_the_first_source_with_a_word_decides() -> None:
    """The second one only fills gaps, also when the first has nothing usable."""
    translate = [
        by_word({"dog": ["hond"], "cat": ["huis kat"]}),
        by_concept({"dog": ["joekel"], "cat": ["kat"]}),
    ]
    lexicon = choose_words(NOUNS, count=3, choose=most_common, translate=translate).lexicon
    assert [(w.text, w.concept) for w in lexicon.words if w.language == "dutch"] == [("hond", "dog"), ("kat", "cat")]


@pytest.mark.spec("LEXICON-6", "LEXICON-7")
def test_a_text_keeps_one_meaning() -> None:
    """A Dutch word goes with the most common noun, and is left out if the same text is another English word."""
    translate = [by_word({"animal": ["beest", "dog"], "dog": ["beest", "dog"], "cat": ["cat"]})]
    chosen = choose_words(NOUNS, count=3, choose=most_common, translate=translate)
    dutch = [(word.text, word.concept) for word in chosen.lexicon.words if word.language == "dutch"]
    assert dutch == [("beest", "animal"), ("cat", "cat")]
    assert chosen.left_out == ("dog",)
