"""Creating tokens, and saying what is known about them. Shown in tutorial/tokens.md and tutorial/features.md."""

# --8<-- [start:token-imports]
from caspr.core.tokens import Feature, Token

# --8<-- [end:token-imports]
# isort: split
from pathlib import Path

import pytest

# --8<-- [start:source-imports]
from caspr.data.features import DeclaredFeatures, default_features, read_features, shuffle_features

# --8<-- [end:source-imports]


def test_create_a_token() -> None:
    """A token is a key and a value."""
    # --8<-- [start:create]
    dutch = Token(key="language", value="dutch")

    assert dutch == Token.of("language:dutch")
    assert str(dutch) == "language:dutch"
    # --8<-- [end:create]


def test_everything_is_a_token() -> None:
    """A letter, a label and a task are made in the same way."""
    # --8<-- [start:everything]
    letter = Token.of("character:a")
    label = Token.of("relation:entailment")
    task = Token.of("task:entailment")
    # --8<-- [end:everything]
    assert [token.key for token in (letter, label, task)] == ["character", "relation", "task"]


def test_a_colon_can_be_a_value() -> None:
    """Only the first colon splits."""
    # --8<-- [start:colon]
    colon = Token.of("character::")

    assert colon.key == "character"
    assert colon.value == ":"
    # --8<-- [end:colon]


def test_a_token_needs_a_key_and_a_value() -> None:
    """A mistake is an error right away, and not a strange vector later."""
    # --8<-- [start:mistake]
    with pytest.raises(ValueError, match="a token needs a key and a value, got 'dutch:'"):
        Token.of("dutch")
    # --8<-- [end:mistake]


def test_add_a_feature() -> None:
    """A feature is a role and another token."""
    # --8<-- [start:feature]
    germanic = Feature(role=Token.of("role:has_property"), token=Token.of("family:germanic"))
    dutch = Token.of("language:dutch", germanic)

    assert dutch.features == (germanic,)
    # --8<-- [end:feature]


def test_features_make_another_token() -> None:
    """The features belong to the token, so they count when two tokens are compared."""
    # --8<-- [start:equality]
    germanic = Feature(role=Token.of("role:has_property"), token=Token.of("family:germanic"))

    assert Token.of("language:dutch", germanic) != Token.of("language:dutch")
    assert str(Token.of("language:dutch", germanic)) == str(Token.of("language:dutch"))
    # --8<-- [end:equality]


def test_say_how_much_something_holds() -> None:
    """The weight compares features, and the polarity turns one around."""
    # --8<-- [start:weight]
    similar_to = Token.of("role:similar_to")
    dutch = Token.of(
        "language:dutch",
        Feature(role=similar_to, token=Token.of("language:german"), weight=0.8),
        Feature(role=similar_to, token=Token.of("language:english"), weight=0.5),
    )
    # --8<-- [end:weight]
    # --8<-- [start:polarity]
    negative = Token.of(
        "sentiment:negative",
        Feature(role=Token.of("role:has_property"), token=Token.of("sentiment:positive"), polarity=-1.0),
    )
    # --8<-- [end:polarity]
    assert [feature.weight for feature in dutch.features] == [0.8, 0.5]
    assert negative.features[0].polarity == -1


def test_features_have_features() -> None:
    """Dutch is Germanic, and Germanic is part of Indo-European."""
    # --8<-- [start:nested]
    indo_european = Feature(role=Token.of("role:part_of"), token=Token.of("family:indo_european"))
    germanic = Token.of("family:germanic", indo_european)
    dutch = Token.of("language:dutch", Feature(role=Token.of("role:has_property"), token=germanic))

    assert dutch.features[0].token.features[0].token == Token.of("family:indo_european")
    # --8<-- [end:nested]


def test_look_up_what_caspr_knows() -> None:
    """Letters and ten languages come with the library."""
    # --8<-- [start:defaults]
    known = default_features()

    assert [str(feature.token) for feature in known.features(Token.of("character:é"))] == [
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
    assert default_features().features(Token.of("language:klingon")) == ()
    # --8<-- [end:nothing-known]


def test_read_your_own_features() -> None:
    """A TOML file has a list of features per token."""
    folder = Path(__file__).parent
    # --8<-- [start:read]
    own = read_features(folder / "frisian.toml")

    similar, family = own.features(Token.of("language:frisian"))
    assert str(similar.token) == "language:dutch"
    assert similar.weight == 0.9
    assert str(family.token) == "family:germanic"
    # --8<-- [end:read]
    # --8<-- [start:combine]
    known = default_features() | own

    assert known.features(Token.of("language:frisian")) == own.features(Token.of("language:frisian"))
    assert known.features(Token.of("language:dutch")) == default_features().features(Token.of("language:dutch"))
    # --8<-- [end:combine]


def test_declare_features_in_python() -> None:
    """The same as a file, for facts that come from a program."""
    # --8<-- [start:table]
    vowel = Feature(role=Token.of("role:has_property"), token=Token.of("sound:vowel"))
    vowels = DeclaredFeatures({Token.of(f"character:{letter}"): (vowel,) for letter in "aeiou"})

    assert vowels.features(Token.of("character:a")) == (vowel,)
    # --8<-- [end:table]


def test_shuffle_features() -> None:
    """The control: as many features, but about the wrong tokens."""
    # --8<-- [start:shuffle]
    known = default_features()
    shuffled = shuffle_features(known, seed=0)

    a = Token.of("character:a")
    assert shuffled.features(a) != known.features(a)
    # --8<-- [end:shuffle]
