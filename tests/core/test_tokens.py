"""Tests of tokens and features."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.core.tokens import Feature, Key, Token, Weighted

HAS_PROPERTY = Token(role="has_property")
GERMANIC = Token(family="germanic")


@pytest.mark.spec("TOKEN-1")
@pytest.mark.parametrize("text", ["language:", ":dutch", "dutch", ""])
def test_a_token_needs_a_key_and_a_value(text: str) -> None:
    """Half a token would silently share its vector with other half tokens."""
    with pytest.raises(ValueError, match="needs a key and a value"):
        Token(text)


@pytest.mark.spec("TOKEN-6")
@pytest.mark.parametrize("pairs", [{}, {"language": "dutch", "family": "germanic"}, {"key": "a", "value": "b"}])
def test_a_token_is_one_pair(pairs: dict[str, str]) -> None:
    """The name of the argument is the key. Two of them could be a feature that was put in the wrong place."""
    with pytest.raises(ValueError, match="one key with one value"):
        Token(features=(), **pairs)
    if pairs:
        with pytest.raises(ValueError, match="one key with one value"):
            Token("language:dutch", features=(), **pairs)


@pytest.mark.spec("TOKEN-7")
@given(key=st.text(min_size=1).filter(lambda key: key != "features"), value=st.text(min_size=1))
def test_a_key_can_be_filled_in_first(key: str, value: str) -> None:
    """Any text can be a key, also one that is no Python name."""
    token = Key(key)(value, features=GERMANIC)
    assert token == Token(**{key: value}, features=GERMANIC)
    assert (token.key, token.value) == (key, value)


@pytest.mark.spec("TOKEN-7")
def test_one_name_is_taken() -> None:
    """Otherwise the value would be read as features."""
    with pytest.raises(ValueError, match="'features' can't be a key"):
        Key("features")


@pytest.mark.spec("TOKEN-2")
@given(key=st.text(min_size=1).filter(lambda key: ":" not in key and key != "features"), value=st.text(min_size=1))
def test_a_token_reads_back_what_it_writes(key: str, value: str) -> None:
    """Any value survives, also one with colons."""
    token = Key(key)(value)
    assert Token(str(token)) == token


@pytest.mark.spec("TOKEN-8")
def test_all_ways_to_write_features_mean_the_same() -> None:
    """The dictionary gives the role, one thing needs no list, and a weight stands beside its feature."""
    german, english = Token(language="german"), Token(language="english")
    similar_to = Token(role="similar_to")
    written = Token(
        language="dutch",
        features={"has_property": GERMANIC, "similar_to": [(Feature(german), 0.8), english]},
    )
    assert written.features == (
        Weighted(Feature(role=HAS_PROPERTY, token=GERMANIC)),
        Weighted(Feature(role=similar_to, token=german), 0.8),
        Weighted(Feature(role=similar_to, token=english)),
    )
    assert Token(language="dutch", features=written.features) == written


@pytest.mark.spec("TOKEN-8")
def test_without_a_dictionary_the_role_is_has_property() -> None:
    """As in the files with features. A feature that has a role keeps it."""
    part_of = Feature(GERMANIC, role=Token(role="part_of"))
    token = Token(language="dutch", features=[GERMANIC, part_of])
    assert token.features == (Weighted(Feature(role=HAS_PROPERTY, token=GERMANIC)), Weighted(part_of))
    assert Token(language="dutch", features=GERMANIC).features == token.features[:1]


@pytest.mark.spec("TOKEN-9")
def test_features_one_by_one() -> None:
    """Each method adds one, in the same way as the dictionary does. A token can be given in three ways."""
    german = Token(language="german")
    line_by_line = (
        Token(language="dutch")
        .has_property(family="germanic")
        .is_a("concept:language")
        .part_of(family="indo_european")
        .similar_to(german, weight=0.8, polarity=0.5)
        .feature("borrows_from", language="french")
    )
    assert line_by_line == Token(
        language="dutch",
        features={
            "has_property": GERMANIC,
            "is_a": "concept:language",
            "part_of": "family:indo_european",
            "similar_to": (Feature(german, polarity=0.5), 0.8),
            "borrows_from": "language:french",
        },
    )


@pytest.mark.spec("TOKEN-9")
def test_adding_a_feature_gives_another_token() -> None:
    """So a token that is used elsewhere never changes behind your back."""
    plain = Token(language="dutch")
    assert plain.has_property(GERMANIC) != plain
    assert plain.features == ()


@pytest.mark.spec("TOKEN-9")
def test_a_feature_points_to_one_token() -> None:
    """Not to two, and not to none. A weight is a number here, and a key called "weight" needs a text."""
    plain = Token(language="dutch")
    with pytest.raises(ValueError, match="points to one token"):
        plain.similar_to(GERMANIC, language="german")
    with pytest.raises(ValueError, match="one key with one value"):
        plain.similar_to("language:english", language="german")
    with pytest.raises(ValueError, match="one key with one value"):
        plain.similar_to()
    assert plain.has_property("weight:heavy").features[0].feature.token == Token(weight="heavy")


def test_features_can_be_replaced() -> None:
    """The token itself never changes."""
    plain = Token(language="dutch")
    assert plain.with_features(GERMANIC) == Token(language="dutch", features=GERMANIC)
    assert plain.with_features(GERMANIC).with_features(()) == plain == Token(language="dutch")


@pytest.mark.spec("TOKEN-3")
def test_tokens_are_compared_by_what_they_say() -> None:
    """Two tokens that say the same are one, and another feature makes another token."""

    def dutch(polarity: float) -> Token:
        return Token(language="dutch", features=Feature(role=HAS_PROPERTY, token=GERMANIC, polarity=polarity))

    assert len({dutch(1.0), dutch(1.0), dutch(0.5), Token(language="dutch")}) == 3


@pytest.mark.spec("TOKEN-4")
def test_a_role_has_the_key_role() -> None:
    """Switching the role and the token by mistake is an error."""
    with pytest.raises(ValueError, match="got 'family:germanic'"):
        Feature(role=GERMANIC, token=HAS_PROPERTY)


@pytest.mark.spec("TOKEN-5")
def test_polarity_and_weight_are_one_unless_declared() -> None:
    """A simple feature needs neither."""
    [(feature, weight)] = Token(language="dutch", features=GERMANIC).features
    assert (feature.polarity, weight) == (1.0, 1.0)


@pytest.mark.spec("TOKEN-5")
@pytest.mark.parametrize("polarity", [-1.1, 1.1, math.nan])
def test_a_polarity_outside_its_range_is_refused(polarity: float) -> None:
    """More than fully, or not a number, has no meaning."""
    with pytest.raises(ValueError, match="polarity"):
        Feature(role=HAS_PROPERTY, token=GERMANIC, polarity=polarity)


@pytest.mark.spec("TOKEN-5")
@pytest.mark.parametrize("weight", [-0.1, math.inf, math.nan])
def test_a_weight_outside_its_range_is_refused(weight: float) -> None:
    """A negative or infinite weight would break the average of a group."""
    with pytest.raises(ValueError, match="weight"):
        Token(language="dutch", features=(Feature(GERMANIC), weight))
