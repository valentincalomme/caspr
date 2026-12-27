"""Reads the forms of words, such as the plural "dogs" of "dog", from UniMorph and from treebanks.

Spec: specs/data/inflection.md
"""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path

from caspr.core.tokens import Token
from caspr.data.adapters import Adapter, Corpus, Derive, TakeSegment, written_in
from caspr.data.manifest import Files
from caspr.data.records import Language, Text
from caspr.data.sources import ListSource, Raw
from caspr.data.treebanks import sentences

INFLECTED: Mapping[Language, str] = {"en": "eng", "nl": "nld", "fr": "fra", "de": "deu"}
WITHOUT_NOUNS: tuple[Language, ...] = ("nl", "fr")  # in UniMorph
UNUSUAL = frozenset({"Typo=Yes", "Abbr=Yes"})
PROPERTIES: Mapping[str, tuple[Token, ...]] = {  # what isn't here is not used
    code: tuple(map(Token, tokens))
    for code, tokens in {
        "N": ("word_class:noun",),
        "V": ("word_class:verb",),
        "ADJ": ("word_class:adjective",),
        "V.PTCP": ("word_class:verb", "form:participle"),
        "SG": ("number:singular",),
        "PL": ("number:plural",),
        "NOM": ("case:nominative",),
        "GEN": ("case:genitive",),
        "DAT": ("case:dative",),
        "ACC": ("case:accusative",),
        "PRS": ("tense:present",),
        "PST": ("tense:past",),
        "1": ("person:first",),
        "2": ("person:second",),
        "3": ("person:third",),
        "CMPR": ("degree:comparative",),
        "SPRL": ("degree:superlative",),
    }.items()
}


def inflection(file: Files, *, language: Language) -> Corpus:
    """Words of one language, each with all of its forms."""
    return _corpus("unimorph", lambda: _words(file(f"unimorph-{language}")), language)


def treebank_nouns(file: Files, *, language: Language) -> Corpus:
    """Nouns that stand in a treebank both in the singular and in the plural, each with its plural."""
    return _corpus("treebank_nouns", lambda: _nouns(sentences(file, language)), language)


def _corpus(name: str, words: Callable[[], list[Raw]], language: Language) -> Corpus:
    return Corpus(
        name=name,
        open=lambda: ListSource(words()),
        adapter=Adapter(
            segments=(TakeSegment(key="word", into="word"),),
            labels=(Derive(into="form", function=_forms), written_in(language)),
        ),
    )


def _words(path: Path) -> list[Raw]:
    """Put the forms of a word together. Every line has a word, a form of it, and what kind of form that is."""
    found: dict[str, list[tuple[str, str]]] = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            word, form, kind = line.split("\t")[:3]
            found.setdefault(word, []).append((form, kind))
    return [{"word": word, "forms": forms} for word, forms in found.items()]


def _nouns(found: Iterable[Raw]) -> list[Raw]:
    """Take the plural that occurs most. A noun of several parts, a diminutive and a name don't count."""
    singular: set[str] = set()
    plurals: dict[str, Counter[str]] = {}
    for sentence in found:
        words = sentence["words"]
        for _, form, noun, kind, tag, features in words if isinstance(words, list) else ():
            has = set(features.split("|"))
            if kind != "NOUN" or has & UNUSUAL or "dim" in tag.split("|") or not (noun.isalpha() and noun.islower()):
                continue
            if "Number=Sing" in has and form.lower() == noun:
                singular.add(noun)
            if "Number=Plur" in has:
                plurals.setdefault(noun, Counter())[form.lower()] += 1
    return [
        {"word": noun, "forms": [(forms.most_common(1)[0][0], "N;PL")]}
        for noun, forms in plurals.items()
        if noun in singular
    ]


def _forms(raw: Raw) -> Iterator[tuple[Text, None]]:
    forms = raw["forms"]
    for form, kind in forms if isinstance(forms, list) else ():
        yield Text(form, frozenset(token for code in kind.split(";") for token in PROPERTIES.get(code, ()))), None
