"""Reads the forms of words, such as the plural "dogs" of "dog", from UniMorph and from treebanks.

Spec: specs/data/inflection.md
"""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import product
from pathlib import Path
from unicodedata import category

from caspr.core.tokens import Token
from caspr.data.adapters import Adapter, Corpus, Derive, Take, TakeSegment, written_in
from caspr.data.manifest import Files
from caspr.data.records import Language, Text
from caspr.data.sources import ListSource, Raw
from caspr.data.treebanks import sentences

INFLECTED: Mapping[Language, str] = {"en": "eng", "nl": "nld", "fr": "fra", "de": "deu"}
GENDERS = {"Com": "common", "Neut": "neuter", "Masc": "masculine", "Fem": "feminine"}
GENDERED: tuple[Language, ...] = ("nl", "fr", "de", "es", "hi")
MOSTLY = 0.9  # the share that has to agree, because treebanks have mistakes and some nouns have two genders
WITHOUT_NOUNS: tuple[Language, ...] = ("nl", "fr")  # in UniMorph
UNUSUAL = frozenset({"Typo", "Abbr"})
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
        "FUT": ("tense:future",),
        "IND": ("mood:indicative",),
        "SBJV": ("mood:subjunctive",),
        "COND": ("mood:conditional",),
        "IMP": ("mood:imperative",),
        "1": ("person:first",),
        "2": ("person:second",),
        "3": ("person:third",),
        "CMPR": ("degree:comparative",),
        "SPRL": ("degree:superlative",),
    }.items()
}


MOODS, PERSONS, NUMBERS = ("IND", "SBJV", "COND", "IMP"), ("1", "2", "3"), ("SG", "PL")
TENSES = {"PRS", "PST", "FUT"}
FRENCH_PAST = {"IPFV": Token("tense:imperfect"), "PFV": Token("tense:past_historic")}  # il parlait, il parla


def inflection(file: Files, *, language: Language) -> Corpus:
    """Words of one language, each with all of its forms."""
    return _corpus("unimorph", lambda: _words(file(f"unimorph-{language}")), language)


def treebank_nouns(file: Files, *, language: Language) -> Corpus:
    """Nouns that stand in a treebank both in the singular and in the plural, each with its plural."""
    return _corpus("treebank_nouns", lambda: _nouns(sentences(file, language)), language)


def noun_genders(file: Files, *, language: Language) -> Corpus:
    """Nouns by themselves, each with its gender. In Dutch, common is "de" and neuter is "het"."""
    return Corpus(
        name="noun_genders",
        open=lambda: ListSource(_genders(sentences(file, language))),
        adapter=Adapter(
            segments=(TakeSegment(key="word", into="word"),),
            labels=(Take(key="gender", into="gender"), written_in(language)),
        ),
    )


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
    """Take the plural that occurs most, of the nouns that are there in both numbers."""
    singular: set[str] = set()
    plurals: dict[str, Counter[str]] = {}
    for form, noun, has in _usual(found):
        if not noun.islower():  # a name
            continue
        if has.get("Number") == "Sing" and form.lower() == noun:
            singular.add(noun)
        if has.get("Number") == "Plur":
            plurals.setdefault(noun, Counter())[form.lower()] += 1
    return [
        {"word": noun, "forms": [(forms.most_common(1)[0][0], "N;PL")]}
        for noun, forms in plurals.items()
        if noun in singular
    ]


def _genders(found: Iterable[Raw]) -> list[Raw]:
    """Take the gender that a noun nearly always has."""
    counted: dict[str, Counter[str]] = {}
    for _, noun, has in _usual(found):
        if has.get("Gender") in GENDERS:
            counted.setdefault(noun, Counter())[GENDERS[has["Gender"]]] += 1
    most = {noun: genders.most_common(1)[0] for noun, genders in counted.items()}
    return [
        {"word": noun, "gender": gender}
        for noun, (gender, count) in most.items()
        if count >= MOSTLY * counted[noun].total()
    ]


def _usual(found: Iterable[Raw]) -> Iterator[tuple[str, str, Mapping[str, str]]]:
    """Give the form, the lemma and the features of nouns. One of several parts or a diminutive doesn't count."""
    for sentence in found:
        words = sentence["words"]
        for _, form, noun, kind, tag, features in words if isinstance(words, list) else ():
            has = dict(one.split("=", 1) for one in features.split("|") if "=" in one)
            if (
                kind == "NOUN"
                and not has.keys() & UNUSUAL
                and "dim" not in tag.split("|")
                and all(category(character)[0] in "LM" for character in noun)  # letters, and vowel signs in Hindi
            ):
                yield form, noun, has


def _forms(raw: Raw) -> Iterator[tuple[Text, None]]:
    forms = raw["forms"]
    for form, kind in forms if isinstance(forms, list) else ():
        for properties in _properties(frozenset(kind.split(";"))):
            yield Text(form, properties), None


def _properties(codes: frozenset[str]) -> Iterator[frozenset[Token]]:
    """Say what a form is like. One that holds for several persons, such as "walked", is given for each of them."""
    choices = []
    if "V" in codes and codes & (TENSES | {"COND"}) and "V.PTCP" not in codes:
        # What a form of a verb with a tense doesn't mention is open, and without a mood it states a fact
        choices = [group for group in (PERSONS, NUMBERS) if not codes & set(group)]
        codes = codes if codes & set(MOODS) else codes | {"IND"}
    past = {token for code, token in FRENCH_PAST.items() if code in codes}
    for added in product(*choices):
        found = {token for code in codes | set(added) for token in PROPERTIES.get(code, ())}
        yield frozenset(found - {Token("tense:past")} | past if past else found)
