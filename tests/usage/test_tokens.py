"""Creating tokens, and saying what is known about them. Shown in tutorial/tokens.md and tutorial/features.md."""

# --8<-- [start:token-imports]
from caspr.core.tokens import Feature, Key, Token

# --8<-- [end:token-imports]
# isort: split
from pathlib import Path

import pytest

# --8<-- [start:source-imports]
from caspr.core.serialize import deserialize, serialize
from caspr.data.features import Declare, DeclaredFeatures, default_features, read_features, shuffle_features

# --8<-- [end:source-imports]
# isort: split
# --8<-- [start:words-imports]
from caspr.core.requests import PlacedToken, Request
from caspr.data.segments import SegmentInput, Shown
from caspr.data.words import WordSpans

# --8<-- [end:words-imports]


def test_create_a_token() -> None:
    """A token is a key and a value."""
    # --8<-- [start:create]
    dutch = Token(language="dutch")

    assert dutch.key == "language"
    assert dutch.value == "dutch"
    # --8<-- [end:create]
    # --8<-- [start:text]
    assert str(dutch) == "language:dutch"
    assert Token("language:dutch") == dutch
    # --8<-- [end:text]


def test_fill_in_the_key_once() -> None:
    """Shorter for many tokens of one kind."""
    # --8<-- [start:key]
    language = Key("language")

    assert language("dutch") == Token(language="dutch")
    # --8<-- [end:key]


def test_everything_is_a_token() -> None:
    """A letter, a label and a task are made in the same way."""
    # --8<-- [start:everything]
    letter = Token(character="a")
    label = Token(relation="entailment")
    task = Token(task="entailment")
    # --8<-- [end:everything]
    assert [token.key for token in (letter, label, task)] == ["character", "relation", "task"]


def test_any_text_can_be_a_value() -> None:
    """Nothing in a value has a special meaning."""
    # --8<-- [start:colon]
    colon = Token(character=":")

    assert Token("character::") == colon
    # --8<-- [end:colon]


def test_a_token_needs_a_key_and_a_value() -> None:
    """A mistake is an error right away, and not a strange vector later."""
    # --8<-- [start:mistake]
    with pytest.raises(ValueError, match="one key with one value"):
        Token(language="dutch", family="germanic")
    with pytest.raises(ValueError, match="needs a key and a value, got 'language:'"):
        Token(language="")
    # --8<-- [end:mistake]


def test_add_a_feature() -> None:
    """A feature is a role and another token."""
    # --8<-- [start:feature]
    dutch = Token(language="dutch").has_property(family="germanic")

    [(germanic, _)] = dutch.features
    assert germanic.role == Token(role="has_property")
    assert germanic.token == Token(family="germanic")
    # --8<-- [end:feature]


def test_several_features() -> None:
    """One on each line, or all of them in a dictionary."""
    # --8<-- [start:several]
    dutch = (
        Token(language="dutch")
        .has_property(family="germanic")
        .has_property(script="latin")
        .similar_to(language="german")
        .feature("borrows_from", language="french")
    )
    # --8<-- [end:several]
    # --8<-- [start:dictionary]
    same = Token(
        language="dutch",
        features={
            "has_property": ["family:germanic", "script:latin"],
            "similar_to": "language:german",
            "borrows_from": "language:french",
        },
    )

    assert same == dutch
    # --8<-- [end:dictionary]


def test_features_make_another_token() -> None:
    """The features belong to the token, so they count when two tokens are compared."""
    # --8<-- [start:equality]
    plain = Token(language="dutch")
    described = plain.has_property(family="germanic")

    assert described != plain
    assert str(described) == str(plain)
    # --8<-- [end:equality]


def test_say_how_much_something_holds() -> None:
    """The weight compares features, and the polarity turns one around."""
    # --8<-- [start:weight]
    dutch = Token(language="dutch").similar_to(language="german", weight=0.8).similar_to(language="english", weight=0.5)
    # --8<-- [end:weight]
    # --8<-- [start:polarity]
    negative = Token(sentiment="negative").has_property(sentiment="positive", polarity=-1)
    # --8<-- [end:polarity]
    assert [weight for _, weight in dutch.features] == [0.8, 0.5]
    assert negative.features[0].feature.polarity == -1


def test_features_have_features() -> None:
    """Dutch is Germanic, and Germanic is part of Indo-European."""
    # --8<-- [start:nested]
    germanic = Token(family="germanic").part_of(family="indo_european")
    dutch = Token(language="dutch").has_property(germanic)

    assert dutch.features[0].feature.token.features[0].feature.token == Token(family="indo_european")
    # --8<-- [end:nested]


def test_look_up_what_caspr_knows() -> None:
    """Letters and ten languages come with the library."""
    # --8<-- [start:defaults]
    known = default_features()

    assert [str(feature.token) for feature, _ in known.features(Token(character="é"))] == [
        "symbol:letter",
        "script:latin",
        "letter:e",
        "case:lower",
        "accent:acute",
        "sound:vowel",
    ]
    # --8<-- [end:defaults]


def test_nothing_is_known_about_an_undescribed_token() -> None:
    """That is fine, and not an error."""
    # --8<-- [start:nothing-known]
    assert default_features().features(Token(language="klingon")) == ()
    # --8<-- [end:nothing-known]


def test_a_token_holds_only_what_was_written() -> None:
    """A feature points to another token by name, and nothing is looked up along the way."""
    # --8<-- [start:explicit]
    dutch = Token(language="dutch").similar_to(language="german")
    assert dutch.features[0].feature.token.features == ()  # only the name of German

    german = Token(language="german").has_property(family="germanic")
    dutch = Token(language="dutch").similar_to(german)
    assert dutch.features[0].feature.token.features == german.features
    # --8<-- [end:explicit]


def test_a_token_in_a_file() -> None:
    """Every token that has features gets an entry of its own."""
    folder = Path(__file__).parent
    # --8<-- [start:in-code]
    germanic = Token(family="germanic").part_of(family="indo_european")
    dutch = Token(language="dutch").similar_to(language="german", weight=0.8).has_property(germanic)
    # --8<-- [end:in-code]
    # --8<-- [start:same-in-file]
    table = read_features(folder / "dutch.toml")

    (to_german, _), (to_germanic, _) = table.features(dutch)
    assert to_german == dutch.features[0].feature
    assert to_germanic.token == Token(family="germanic")  # only the name, as in the file
    assert table.features(to_germanic.token) == germanic.features  # from its own entry
    # --8<-- [end:same-in-file]


def test_write_a_token_out() -> None:
    """Everything about it in one place, down to a maximum depth."""
    folder = Path(__file__).parent
    # --8<-- [start:looked-up]
    declare = Declare(source=read_features(folder / "dutch.toml"), levels=2)
    dutch = declare.token(Token(language="dutch"))
    # --8<-- [end:looked-up]
    # --8<-- [start:serialize]
    assert serialize(dutch, levels=2) == {
        "token": "language:dutch",
        "features": [
            {"role": "similar_to", "token": "language:german", "weight": 0.8},
            {
                "role": "has_property",
                "token": "family:germanic",
                "features": [{"role": "part_of", "token": "family:indo_european"}],
            },
        ],
    }
    # --8<-- [end:serialize]
    # --8<-- [start:levels]
    assert serialize(dutch, levels=0) == {"token": "language:dutch"}
    assert deserialize(serialize(dutch, levels=2)) == dutch
    # --8<-- [end:levels]


def test_read_your_own_features() -> None:
    """A TOML file has a list of features per token."""
    folder = Path(__file__).parent
    # --8<-- [start:read]
    own = read_features(folder / "frisian.toml")

    (similar, weight), (family, _) = own.features(Token(language="frisian"))
    assert str(similar.token) == "language:dutch"
    assert weight == 0.9
    assert str(family.token) == "family:germanic"
    # --8<-- [end:read]
    # --8<-- [start:combine]
    known = default_features() | own

    assert known.features(Token(language="frisian")) == own.features(Token(language="frisian"))
    assert known.features(Token(language="dutch")) == default_features().features(Token(language="dutch"))
    # --8<-- [end:combine]


def test_declare_features_in_python() -> None:
    """The same as a file, for facts that come from a program."""
    # --8<-- [start:table]
    vowel = Feature(Token(sound="vowel"))
    vowels = DeclaredFeatures({Token(character=letter): (vowel,) for letter in "aeiou"})

    assert vowels.features(Token(character="a")) == ((vowel, 1),)
    # --8<-- [end:table]


def test_shuffle_features() -> None:
    """The control: as many features, but about the wrong tokens."""
    # --8<-- [start:shuffle]
    known = default_features()
    shuffled = shuffle_features(known, seed=0)

    a = Token(character="a")
    assert shuffled.features(a) != known.features(a)
    # --8<-- [end:shuffle]


def test_say_what_words_mean() -> None:
    """A span on every word, with its concept if that is certain."""
    # --8<-- [start:words]
    meanings = DeclaredFeatures({Token("english:guitar"): {"means": "concept:guitar"}})
    concepts = DeclaredFeatures({Token("concept:guitar"): {"is_a": "concept:instrument"}})
    declare = Declare(source=concepts, levels=2, words=WordSpans(known=meanings))

    text = Shown(token=Token(segment="text").has_property(language="english"), text="a guitar")
    candidates = (Token(answer="yes"), Token(answer="no"))
    task = PlacedToken(token=Token(task="about_music"), start=0, end=8)
    request = Request(input=SegmentInput()([text]), task=task, candidates=candidates)
    a, guitar = declare.request(request).input.tokens[-2:]

    assert (a.start, a.end, a.token) == (0, 1, Token(segment="word"))
    assert (guitar.start, guitar.end) == (2, 8)
    assert serialize(guitar.token, levels=2) == {
        "token": "segment:word",
        "features": [
            {
                "role": "means",
                "token": "concept:guitar",
                "features": [{"role": "is_a", "token": "concept:instrument"}],
            }
        ],
    }
    # --8<-- [end:words]
