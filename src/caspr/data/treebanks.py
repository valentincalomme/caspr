"""Reads sentences from Universal Dependencies: the class of every word, such as noun, and its case.

Spec: specs/data/treebanks.md
"""

from collections.abc import Iterator, Mapping
from pathlib import Path

from caspr.data.adapters import Adapter, Corpus, Derive, TakeSegment, UnusableError, written_in
from caspr.data.manifest import Files
from caspr.data.records import At, Choice, Language
from caspr.data.sources import ListSource, Raw

TREEBANKS: Mapping[Language, tuple[str, str]] = {  # the name of the repository and of its files
    "en": ("UD_English-EWT", "en_ewt"),
    "nl": ("UD_Dutch-Alpino", "nl_alpino"),
    "fr": ("UD_French-GSD", "fr_gsd"),
    "de": ("UD_German-GSD", "de_gsd"),
    "es": ("UD_Spanish-GSD", "es_gsd"),
    "zh": ("UD_Chinese-GSDSimp", "zh_gsdsimp"),
    "ja": ("UD_Japanese-GSD", "ja_gsd"),
    "ar": ("UD_Arabic-PADT", "ar_padt"),
    "hi": ("UD_Hindi-HDTB", "hi_hdtb"),
    "fi": ("UD_Finnish-TDT", "fi_tdt"),
}
CLASSES = {
    "ADJ": "adjective",
    "ADP": "adposition",
    "ADV": "adverb",
    "AUX": "auxiliary",
    "CCONJ": "coordinating_conjunction",
    "DET": "determiner",
    "INTJ": "interjection",
    "NOUN": "noun",
    "NUM": "numeral",
    "PART": "particle",
    "PRON": "pronoun",
    "PROPN": "proper_noun",
    "PUNCT": "punctuation",
    "SCONJ": "subordinating_conjunction",
    "SYM": "symbol",
    "VERB": "verb",
    "X": "other",
}

WITH_CASE = frozenset({"NOUN", "PROPN", "PRON", "DET", "ADJ", "NUM"})
CASES = {
    "Nom": "nominative",
    "Acc": "accusative",
    "Dat": "dative",
    "Gen": "genitive",
    "Par": "partitive",
    "Ine": "inessive",
    "Ela": "elative",
    "Ill": "illative",
    "Ade": "adessive",
    "Abl": "ablative",
    "All": "allative",
    "Ess": "essive",
    "Tra": "translative",
    "Ins": "instrumental",
    "Abe": "abessive",
    "Com": "comitative",
}


def treebank(file: Files, *, language: Language) -> Corpus:
    """The sentences of one treebank per language."""
    return Corpus(
        name="treebank",
        open=lambda: ListSource(list(sentences(file, language))),
        adapter=Adapter(
            name="name",
            segments=(TakeSegment(key="text", into="text"),),
            labels=(
                Derive(into="word_class", function=_classes),
                Derive(into="case", function=_cases),
                written_in(language),
            ),
            clean=lambda text: text,  # the words are looked up in it
        ),
    )


def sentences(file: Files, language: Language) -> Iterator[Raw]:
    """Read all three parts. Every word has its number, form, lemma, class, own tag of the treebank, and features."""
    repository, start = TREEBANKS[language]
    for part in ("train", "dev", "test"):
        yield from _sentences(file(f"treebanks/{repository}/r2.16/{start}-ud-{part}.conllu"))


def _sentences(path: Path) -> Iterator[Raw]:
    """Read one sentence per block. Comments start with a #, and every other line is about a word."""
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        lines = block.strip("\n").split("\n")
        comments = dict(line[2:].split(" = ", 1) for line in lines if line.startswith("# ") and " = " in line)
        words = [tuple(line.split("\t")[:6]) for line in lines if line and not line.startswith("#")]
        if words:
            yield {"name": comments["sent_id"], "text": comments["text"], "words": words}


def _classes(raw: Raw) -> Iterator[tuple[Choice, At]]:
    for at, kind, _ in _words(raw):
        yield Choice(CLASSES[kind]), at


def _cases(raw: Raw) -> Iterator[tuple[Choice, At]]:
    """Give the case of nouns and of what goes with them. A word that can have two, as in Spanish, gets none."""
    for at, kind, features in _words(raw):
        case = CASES.get(dict(one.split("=", 1) for one in features.split("|") if "=" in one).get("Case", ""))
        if case is not None and kind in WITH_CASE:
            yield Choice(case), at


def _words(raw: Raw) -> Iterator[tuple[At, str, str]]:
    """Find every word in the text, from left to right, with its class and its features.

    Some words are written as one, such as "du" for "de le" in French. A line with "3-4" says so. They have several
    classes, so nothing is said about them.
    """
    text, words = str(raw["text"]), raw["words"]
    at, inside = 0, 0
    for number, form, _, kind, _, features in words if isinstance(words, list) else ():
        first, _, last = number.partition("-")
        if "." in number or int(first) <= inside:  # a word that was left out, or a part of one that is found already
            continue
        start = text.find(form, at)
        if start < 0:
            reason = "words of another text"
            raise UnusableError(reason)
        at = start + len(form)
        if last:
            inside = int(last)
        else:
            yield At(0, start, at), kind, features
