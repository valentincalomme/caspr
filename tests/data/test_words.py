"""Tests of the spans on words, and what they mean. The resources are made up, but look real."""

import io
import os
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.core.requests import Example, Input, PlacedToken, Ranked, Target
from caspr.core.tokens import Token
from caspr.data.features import Declare, shuffle_features
from caspr.data.segments import SPAN, SegmentInput, Shown
from caspr.data.words import WordSpans, bare_spans, concept_features, read_words, word_features
from caspr.experiments import train
from caspr.experiments.build import build_declare
from caspr.experiments.settings import FeatureSettings, GatedSettings

ENGLISH = {"dog": ["1-n"], "bank": ["2-n", "3-n"], "it": ["4-n"], "run": ["5-v"], "rome": ["6-n"], "guitar": ["7-n"]}
DUTCH = {"hond": ["1-n"], "de": ["4-n"], "gitaar": ["7-n"]}
BROADER = {"1-n": "8-n", "8-n": "9-n", "7-n": "9-n"}
TREEBANKS = {
    "en": "dog dog NOUN,Bank bank NOUN,it it PRON,runs run VERB,run run VERB,Rome Rome PROPN,saw see VERB,saw saw NOUN",
    "nl": "hond hond NOUN,de de DET,Gitaar gi_taar NOUN",
}


def wordnet(path: Path, language: str, words: dict[str, list[str]], links: str) -> None:
    """Pack the words like the real archive."""
    entries = "".join(
        f'<LexicalEntry id="x"><Lemma writtenForm="{word}" partOfSpeech="{concepts[0][-1]}" />'
        + "".join(f'<Sense id="x" synset="omw-{language}-{concept}" />' for concept in concepts)
        + "</LexicalEntry>"
        for word, concepts in words.items()
    )
    text = f"<Lexicon>{entries}{links}</Lexicon>".encode()
    with tarfile.open(path, "w:xz") as packed:
        info = tarfile.TarInfo("omw/omw.xml")
        info.size = len(text)
        packed.addfile(info, io.BytesIO(text))


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """The resources of both languages. Rome is an instance of a city, and everything else is a kind of something."""
    links = "".join(
        f'<Synset id="omw-en-{concept}"><SynsetRelation target="omw-en-{above}" relType="{relation}" /></Synset>'
        for relation, pairs in (("hypernym", BROADER), ("instance_hypernym", {"6-n": "8-n"}))
        for concept, above in pairs.items()
    )
    wordnet(tmp_path / "wordnet-en", "en", ENGLISH, links)
    wordnet(tmp_path / "wordnet-nl", "nl", DUTCH, "")
    for language, name in (("en", "UD_English-EWT/r2.16/en_ewt"), ("nl", "UD_Dutch-Alpino/r2.16/nl_alpino")):
        rows = [row.split() for row in TREEBANKS[language].split(",")]
        lines = [f"{n}\t{form}\t{lemma}\t{kind}\t_\t_" for n, (form, lemma, kind) in enumerate(rows, start=1)]
        sentence = "\n".join([f"# sent_id = 1\n# text = {' '.join(form for form, *_ in rows)}", *lines])
        for part in ("train", "dev", "test"):
            path = tmp_path / f"treebanks/{name}-ud-{part}.conllu"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(sentence if part == "train" else "", encoding="utf-8")
    return tmp_path


def settings(words: str) -> FeatureSettings:
    """Two levels, and no other features."""
    return FeatureSettings(size=8, levels=2, merge=GatedSettings(kind="gated"), files={}, words=words)  # ty: ignore[invalid-argument-type]


def declare(folder: Path, words: str = "certain", seed: int = 0) -> Declare:
    """Read the resources and declare what is known."""
    return build_declare(settings(words), seed=seed, file=folder.joinpath)


def text(written: str, language: str | None = "english", hidden: frozenset[int] = frozenset()) -> Input:
    """One segment, with its language if the model is told."""
    token = Token(segment="text") if language is None else Token(segment="text").has_property(language=language)
    return SegmentInput()([Shown(token=token, text=written, hidden=hidden)])


def asked(given: Input, *candidates: str) -> Example:
    """Ask something about a text."""
    options = tuple(map(Token, candidates or ("answer:yes", "answer:no")))
    task = PlacedToken(token=Token(task="any"), start=0, end=1)
    return Example(input=given, targets=(Target(task=task, candidates=options, right=Ranked(answer=options[0])),))


def spans(given: Input) -> list[PlacedToken]:
    """The spans on words, from left to right."""
    return [placed for placed in given.tokens if (placed.token.key, placed.token.value) == ("segment", "word")]


def meanings(declared: Declare, given: Input) -> list[str | None]:
    """The concept of every word, or None for a bare span."""
    found = [placed.token.features for placed in spans(declared.example(asked(given)).input)]
    return [features[0].feature.token.value if features else None for features in found]


@pytest.mark.spec("WORDS-1")
def test_every_word_gets_a_span() -> None:
    """Punctuation and Chinese get none. Every segment has its own words, and the rest of the input stays."""
    given = SegmentInput()(
        [Shown(token=Token(segment="premise"), text="A dog, 3 été!"), Shown(token=Token(segment="other"), text="狗 ok")]
    )
    found = bare_spans()(given)
    assert found.tokens[: len(given.tokens)] == given.tokens
    places = [(placed.segment, placed.start, placed.end) for placed in spans(found)]
    assert places == [(0, 0, 1), (0, 2, 5), (0, 7, 8), (0, 9, 12), (1, 2, 4)]


@pytest.mark.spec("WORDS-1")
def test_a_place_without_a_character_ends_a_word() -> None:
    """Something else can be there. A token on the whole input is on no word."""
    letters = [PlacedToken(token=Token(character="a"), start=place, end=place + 1) for place in (0, 1, 3)]
    everything = PlacedToken(token=Token(segment="all"), segment=None, start=0, end=4)
    found = bare_spans()(Input(tokens=(*letters, everything)))
    assert [(placed.start, placed.end) for placed in spans(found)] == [(0, 2), (3, 4)]


@pytest.mark.spec("WORDS-2")
@given(place=st.integers(0, 10))
def test_hidden_characters_are_not_given_away(place: int) -> None:
    """Two texts that differ only in a hidden character get the same spans, also if one of them has a space there."""
    written = "a dog barks"
    known = WordSpans(known=word_features({}))
    changed = [f"{written[:place]}{other}{written[place + 1 :]}" for other in (" ", "z")]
    one, other = (known(text(version, hidden=frozenset({place}))) for version in changed)
    assert one == other


@pytest.mark.spec("WORDS-2")
def test_a_word_with_a_hidden_character_has_no_meaning(folder: Path) -> None:
    """The other dog keeps its meaning."""
    given = text("dog dog", hidden=frozenset({5}))
    assert meanings(declare(folder), given) == ["1-n", None]


@pytest.mark.spec("WORDS-3", "WORDS-4", "WORDS-6")
def test_only_certain_meanings_are_declared(folder: Path) -> None:
    """A bank is two things, "runs" is a form of "run", "it" is a function word, and the treebank has no "guitar"."""
    given = text("Dog bank it run runs guitar Rome cat")
    assert meanings(declare(folder), given) == ["1-n", None, None, "5-v", None, None, "6-n", None]


@pytest.mark.spec("WORDS-3")
@pytest.mark.parametrize(
    ("language", "expected"),
    [("dutch", ["1-n", None, "7-n"]), ("english", [None, None, None]), ("french", [None] * 3), (None, [None] * 3)],
)
def test_a_meaning_belongs_to_a_language(folder: Path, language: str | None, expected: list[str | None]) -> None:
    """Without a language nothing is certain. A Dutch word has the same concept as the English one."""
    assert meanings(declare(folder), text("hond de gitaar", language)) == expected


@pytest.mark.spec("WORDS-3")
def test_a_text_in_two_languages_has_none(folder: Path) -> None:
    """Both can't be right."""
    both = Token(segment="text").has_property(language="dutch").has_property(language="english")
    assert meanings(declare(folder), SegmentInput()([Shown(token=both, text="dog hond")])) == [None, None]


@pytest.mark.spec("WORDS-5")
def test_every_relation_comes_from_wordnet(folder: Path) -> None:
    """A dog is an 8 and therefore a 9. Rome is one example of an 8. The verb has nothing above it."""
    declared = declare(folder).example(asked(text("dog run Rome"))).input
    expected = {"1-n": ["8-n", "9-n"], "5-v": [], "6-n": ["8-n", "9-n"]}
    assert [placed.token for placed in spans(declared)] == [
        SPAN.feature("means", Token(features={"is_a": [f"concept:{one}" for one in above]}, concept=concept))
        for concept, above in expected.items()
    ]


@pytest.mark.spec("WORDS-7")
def test_the_control_swaps_meanings_within_a_language(folder: Path) -> None:
    """No word keeps its own, and what the concepts are a kind of stays true."""
    meant, _ = read_words(folder.joinpath)
    known = word_features(meant)
    shuffled = shuffle_features(known, seed=0)
    assert {str(token): token.key for token in known.table} == {str(token): token.key for token in shuffled.table}
    assert all(known.table[token] != shuffled.table[token] for token in known.table)
    assert meanings(declare(folder, "shuffled"), text("hond gitaar", "dutch")) == ["7-n", "1-n"]
    declared = declare(folder, "shuffled").example(asked(text("hond", "dutch"))).input
    assert spans(declared)[0].token == SPAN.feature("means", Token(concept="7-n").is_a(concept="9-n"))
    orders = {tuple(meanings(declare(folder, "shuffled", seed), text("dog run rome"))) for seed in range(9)}
    assert len(orders) > 1


@pytest.mark.spec("WORDS-8")
def test_the_words_are_counted(folder: Path) -> None:
    """The report of a run says why words have no meaning."""
    added = declare(folder).words
    assert added is not None
    inputs = [text("dog bank it cat"), text("dog", hidden=frozenset({1})), text("dog", None)]
    assert added.report(inputs) == (
        "words: 6, not listed 1, not surely a base form 1, one meaning 1, partly hidden 1, several meanings 1, "
        "unknown language 1"
    )
    assert bare_spans().report(inputs) == "words: 6"


@pytest.mark.spec("FEATURES-21")
def test_a_task_can_hide_what_words_mean(folder: Path) -> None:
    """If the meaning is the question, the span is bare. Other features stay."""
    hidden = replace(declare(folder), hidden_keys=frozenset({"concept"}))
    assert meanings(hidden, text("dog run")) == [None, None]
    [told] = [placed for placed in hidden.example(asked(text("dog"))).input.tokens if placed.token.value == "text"]
    assert told.token == Token(segment="text").has_property(language="english")


@pytest.mark.skipif("CASPR_DATA" not in os.environ, reason="needs all files, with the folder of the manifest")
@pytest.mark.spec("WORDS-3", "WORDS-5")
def test_the_real_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Function words have no meaning, and a guitar is an instrument in both languages."""
    monkeypatch.setattr(train, "DATA", Path(os.environ["CASPR_DATA"]))
    meant, wordnet = read_words(train.file)
    known = word_features(meant)
    for word in ("english:it", "english:are", "english:an", "dutch:de", "dutch:is", "english:dog"):
        assert not known.features(Token(word))
    [english], [dutch] = known.features(Token("english:guitar")), known.features(Token("dutch:gitaar"))
    assert english == dutch
    above = concept_features(known, wordnet).features(english.feature.token)
    assert wordnet.concepts["musical instrument"] & {feature.token.value for feature, _ in above}
