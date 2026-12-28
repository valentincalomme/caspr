"""Tests of looking up features and declaring them."""

import unicodedata
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.core.requests import END, Example, Input, NewText, PlacedToken, Request, Target
from caspr.core.tokens import Feature, Key, Token, Weighted
from caspr.core.vocabulary import Vocabulary
from caspr.data.entailment import NEUTRAL, entailment_request
from caspr.data.features import (
    KNOWN,
    Declare,
    DeclaredFeatures,
    FeatureSource,
    default_features,
    read_features,
    shuffle_features,
)
from caspr.data.segments import SegmentInput

LANGUAGES = """
"language:dutch" = [
  { role = "has_property", token = "family:germanic" },
  { role = "similar_to", token = "language:german", weight = 0.8 },
]
"language:german" = [{ role = "similar_to", token = "language:dutch" }]
"family:germanic" = [{ role = "part_of", token = "family:indo_european" }]
"sentiment:negative" = [{ role = "has_property", token = "sentiment:positive", polarity = -1 }]
"""
DUTCH, GERMAN = Token(language="dutch"), Token(language="german")
A, RUNS = Token(character="a"), entailment_request("a", "an", build=SegmentInput())


def feature(role: str, text: str) -> Feature:
    """Write a feature on one line."""
    return Feature(role=Token(role=role), token=Token(text))


def declared(*pairs: tuple[str, str, str]) -> DeclaredFeatures:
    """A source from (token, role, token), with one feature per token."""
    return DeclaredFeatures({Token(token): (feature(role, other),) for token, role, other in pairs})


def everything(token: Token) -> Iterator[Token]:
    """The tokens that the features of this one point to, at every level."""
    for known, _ in token.features:
        yield known.token
        yield from everything(known.token)


@pytest.fixture
def languages(tmp_path: Path) -> DeclaredFeatures:
    """The features above, read from a file."""
    path = tmp_path / "features.toml"
    path.write_text(LANGUAGES, encoding="utf-8")
    return read_features(path)


@pytest.mark.spec("FEATURES-1")
def test_features_are_read_from_a_file(languages: DeclaredFeatures) -> None:
    """Polarity and weight are 1 unless the file says otherwise, and an unknown token has no features."""
    assert [(str(f.role), str(f.token), f.polarity, weight) for f, weight in languages.features(DUTCH)] == [
        ("role:has_property", "family:germanic", 1.0, 1.0),
        ("role:similar_to", "language:german", 1.0, 0.8),
    ]
    assert languages.features(Token(sentiment="negative"))[0].feature.polarity == -1
    assert languages.features(Token(language="finnish")) == ()


@pytest.mark.spec("FEATURES-19")
def test_a_property_has_a_short_form(tmp_path: Path) -> None:
    """Most features are properties, and a file has to be easy to read and to write."""
    path = tmp_path / "features.toml"
    path.write_text('"character:a" = ["sound:vowel", { role = "part_of", token = "script:latin" }]', encoding="utf-8")
    assert read_features(path).features(A) == (
        (feature("has_property", "sound:vowel"), 1),
        (feature("part_of", "script:latin"), 1),
    )


@pytest.mark.spec("FEATURES-2")
@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        ('{ token = "family:germanic" }', "needs a role"),
        ('{ role = "is_a", token = "family:germanic", wieght = 2 }', "wieght"),
        ('{ role = "is_a", token = "language:dutch" }', "itself"),
    ],
)
def test_a_mistake_in_the_file_is_an_error(tmp_path: Path, entry: str, problem: str) -> None:
    """A misspelled weight would otherwise silently be 1."""
    path = tmp_path / "features.toml"
    path.write_text(f'"language:dutch" = [{entry}]', encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        read_features(path)


@pytest.mark.spec("FEATURES-3")
def test_no_features_changes_nothing() -> None:
    """The version without features differs in nothing else."""
    assert Declare(source=None, levels=2).request(RUNS) == RUNS


@pytest.mark.spec("FEATURES-4")
@given(count=st.integers(2, 12), seed=st.integers(0, 1000))
def test_a_shuffle_swaps_within_a_key(count: int, seed: int) -> None:
    """Nobody keeps their own features, and nothing gets lost."""
    source = declared(
        *((f"language:{i}", "has_property", f"family:{i}") for i in range(count)),
        *((f"character:{i}", "has_property", f"sound:{i}") for i in range(count)),
    )
    shuffled = shuffle_features(source, seed=seed)
    for key, property_key in (("language", "family"), ("character", "sound")):
        given_to = [shuffled.features(Key(key)(str(i)))[0].feature.token for i in range(count)]
        assert all(token.value != str(i) for i, token in enumerate(given_to))
        assert set(given_to) == {Key(property_key)(str(i)) for i in range(count)}


@pytest.mark.spec("FEATURES-5")
def test_a_shuffle_depends_on_the_seed_only() -> None:
    """The control can be repeated."""
    pairs = [(f"language:{i}", "has_property", f"family:{i}") for i in range(10)]
    first = shuffle_features(declared(*pairs), seed=1).table
    assert shuffle_features(declared(*reversed(pairs)), seed=1).table == first
    assert shuffle_features(declared(*pairs), seed=2).table != first


@pytest.mark.spec("FEATURES-6")
def test_a_token_alone_cannot_be_shuffled(languages: DeclaredFeatures) -> None:
    """Leaving it as it is would put a real feature in the control."""
    with pytest.raises(ValueError, match="only token with the key 'family'"):
        shuffle_features(languages, seed=0)


@pytest.mark.spec("FEATURES-7")
def test_every_kind_of_token_gets_its_features() -> None:
    """One mechanism for letters, spans, tasks and labels. What was there already stays, and is not doubled."""
    source = declared(
        ("character:a", "has_property", "sound:vowel"),
        ("segment:premise", "has_property", "order:first"),
        ("task:entailment", "is_a", "task:relation"),
        ("relation:neutral", "is_a", "answer:open"),
    )
    declare = Declare(source=source, levels=1)
    once = declare.request(RUNS)
    found = {token: [str(f.token) for f, _ in token.features] for token in once.tokens() if token.features}
    assert sorted(found.values()) == [["answer:open"], ["order:first"], ["sound:vowel"], ["task:relation"]]
    assert declare.request(once) == once
    more = Declare(source=declared(("character:a", "has_property", "script:latin")), levels=1).request(once)
    assert [str(f.token) for f, _ in more.input.tokens[0].token.features] == ["sound:vowel", "script:latin"]


@pytest.mark.spec("FEATURES-8")
@pytest.mark.parametrize("levels", [1, 2, 3])
def test_loops_end_at_the_last_level(languages: DeclaredFeatures, levels: int) -> None:
    """Dutch is similar to German, German to Dutch, and so on for as many levels as asked."""
    request = Request(input=RUNS.input, task=RUNS.task, candidates=(DUTCH, GERMAN))
    german = Declare(source=languages, levels=levels).request(request).candidates[1]
    chain = []
    while german.features:
        german = german.features[-1].feature.token
        chain.append(str(german))
    assert chain == ["language:dutch", "language:german", "language:dutch"][:levels]


def loop_through_the_answer() -> FeatureSource:
    """A letter that is known to occur in Dutch, directly and through its alphabet."""
    return DeclaredFeatures(
        {
            A: (feature("has_property", "language:dutch"), feature("part_of", "alphabet:dutch")),
            Token(alphabet="dutch"): (feature("has_property", "language:dutch"), feature("is_a", "script:latin")),
            DUTCH: (feature("similar_to", "language:german"),),
        }
    )


@pytest.mark.spec("FEATURES-9")
def test_the_answer_is_not_in_the_input() -> None:
    """Asked for the language, the input says nothing about any language. The candidates still may."""
    asked = Request(input=RUNS.input, task=RUNS.task, candidates=(DUTCH, GERMAN))
    request = Declare(source=loop_through_the_answer(), levels=2).request(asked)
    in_input = {str(token) for placed in request.input.tokens for token in everything(placed.token)}
    assert in_input == {"alphabet:dutch", "script:latin"}
    assert [str(token) for token in everything(request.candidates[0])] == ["language:german"]
    other = Declare(source=loop_through_the_answer(), levels=2).request(RUNS)
    assert DUTCH.key in {token.key for token in everything(other.input.tokens[0].token)}


@pytest.mark.spec("FEATURES-10")
def test_a_role_can_be_hidden_everywhere() -> None:
    """Asked for what a letter is part of, or what something is a kind of, that is not declared."""
    source = declared(("character:a", "is_a", "sound:vowel"), ("task:entailment", "is_a", "task:relation"))
    source.table[Token(relation="neutral")] = (Weighted(feature("has_property", "answer:open")),)
    source.table[Token(answer="open")] = (Weighted(feature("is_a", "answer:any")),)
    request = Declare(source=source, levels=2, hidden_roles=frozenset({Token(role="is_a")})).request(RUNS)
    assert [str(token) for given in request.tokens() for token in everything(given)] == ["answer:open"]


@pytest.mark.spec("FEATURES-11")
def test_the_answer_stays_right() -> None:
    """With its features the answer is another token, and still one of the candidates."""
    example = Example.single(request=RUNS, answer=NEUTRAL)
    source = declared(("relation:neutral", "is_a", "answer:open"), ("relation:entailment", "is_a", "answer:certain"))
    [answer] = Declare(source=source, levels=1).example(example).answers()
    assert (str(answer), str(answer.features[0].feature.token)) == (str(NEUTRAL), "answer:open")


@pytest.mark.spec("FEATURES-22")
def test_what_is_written_is_like_the_candidates() -> None:
    """In training, and for a model that writes. On the input, the same letter can't say what it is like."""
    letters = tuple(Token(character=one) for one in "ab")
    source = declared(("character:a", "similar_to", "character:b"))
    text = Input(tokens=(PlacedToken(token=letters[0], start=0, end=1),))
    new = NewText(input=text, task=Token(task="copy"), candidates=(*letters, END))
    asked = new.ask(1, [new.put(0, letters[0])])
    twice = Example(input=text, targets=(Target.of(asked, letters[1]), Target.of(asked, END)))
    declare = Declare(source=source, levels=1)
    request, example, given = declare.request(asked), declare.example(twice), declare.new_text(new)
    assert request == example.requests()[0] == given.ask(1, [given.put(0, given.candidates[0])])
    assert request.written[0].token == request.candidates[0] == declare.token(letters[0])
    assert request.written[0].token.features
    assert not request.input.tokens[0].token.features
    assert example.targets[0].written[0] is example.targets[1].written[0]  # so that it is in a batch once


def properties(source: FeatureSource, text: str) -> dict[str, str]:
    """What a token has as properties, by key."""
    return {f.token.key: f.token.value for f, _ in source.features(Token(text)) if f.role.value == "has_property"}


@pytest.mark.spec("FEATURES-12")
def test_defaults_are_declared_without_asking() -> None:
    """Every file in the folder counts, and the rest of the request stays as it is."""
    request = Declare(levels=1).request(RUNS)
    assert {"letter:a", "sound:vowel"} <= {str(token) for token in everything(request.input.tokens[0].token)}
    files = list(KNOWN.glob("*.toml"))
    assert len(files) >= 2
    assert default_features().table.keys() == {token for path in files for token in read_features(path).table}


@pytest.mark.spec("FEATURES-13")
def test_another_source_replaces_the_defaults() -> None:
    """No default is mixed in without being asked for."""
    request = Declare(source=declared(("character:n", "is_a", "sound:nasal")), levels=2).request(RUNS)
    assert {str(token) for given in request.tokens() for token in everything(given)} == {"sound:nasal"}


@pytest.mark.spec("FEATURES-14")
def test_own_features_can_be_added_to_the_defaults() -> None:
    """A new language takes one line, and changing what is known about Dutch another."""
    own = declared(("language:frisian", "has_property", "family:germanic"), ("language:dutch", "is_a", "kind:language"))
    both = default_features() | own
    assert properties(both, "language:frisian") == {"family": "germanic"}
    assert both.features(DUTCH) == own.features(DUTCH)
    assert both.features(GERMAN) == default_features().features(GERMAN)


@pytest.mark.spec("FEATURES-15")
def test_a_token_is_described_in_one_file(tmp_path: Path) -> None:
    """Otherwise the name of a file would decide which one counts."""
    paths = [tmp_path / "one.toml", tmp_path / "two.toml"]
    for path in paths:
        path.write_text('"character:a" = []', encoding="utf-8")
    with pytest.raises(ValueError, match=r"'character:a' in .*two.toml was already described"):
        read_features(*paths)


@pytest.mark.spec("FEATURES-16")
def test_a_character_that_is_new_in_the_test_set() -> None:
    """The model never saw this letter, and still knows that it is an "a" with an accent."""
    declare = Declare(source=default_features(), levels=1)
    vocabulary = Vocabulary.of(declare.request(RUNS).tokens())
    new = declare.request(entailment_request("\u00e1", "a", build=SegmentInput())).input.tokens[0].token
    assert not vocabulary.knows(new)
    met = {feature.token.key: vocabulary.knows(feature.token) for feature, _ in new.features}
    assert met["letter"]
    assert not met["accent"]


@pytest.mark.spec("FEATURES-17")
def test_known_letters_agree_with_unicode() -> None:
    """The file is written by hand, so a slip is easily made."""
    marks = {"acute", "grave", "circumflex", "diaeresis", "tilde", "ring above", "cedilla", "caron"}
    source = default_features()
    letters = [token.value for token in source.table if properties(source, str(token)).get("symbol") == "letter"]
    assert len(letters) == 2 * (26 + 24)
    for letter in letters:
        base, *accents = list(unicodedata.normalize("NFD", letter))
        known = properties(source, f"character:{letter}")
        assert known["case"] == ("upper" if letter.isupper() else "lower")
        assert known["letter"] == base.lower()
        names = [
            unicodedata.name(accent).removeprefix("COMBINING ").removesuffix(" ACCENT").lower() for accent in accents
        ]
        assert set(names) <= marks
        assert [known["accent"]] == [name.removesuffix(" above") for name in names] if names else "accent" not in known


@pytest.mark.spec("FEATURES-18")
def test_the_defaults_can_be_shuffled() -> None:
    """The control of experiment A needs no other files."""
    shuffled = shuffle_features(default_features(), seed=0)
    assert shuffled.table.keys() == default_features().table.keys()
    assert shuffled.table != default_features().table


@pytest.mark.spec("FEATURES-20")
def test_one_token_can_be_looked_up() -> None:
    """Dutch and German point to each other, and the levels end that."""
    source = declared(
        ("language:dutch", "similar_to", "language:german"), ("language:german", "similar_to", "language:dutch")
    )
    assert Declare(source=source, levels=1).token(DUTCH) == DUTCH.similar_to(GERMAN)
    assert Declare(source=source, levels=2).token(DUTCH) == DUTCH.similar_to(GERMAN.similar_to(DUTCH))
