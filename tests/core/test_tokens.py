"""Tests of tokens and features."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.core.tokens import Feature, Token

HAS_PROPERTY = Token.of("role:has_property")
GERMANIC = Token.of("family:germanic")


@pytest.mark.spec("TOKEN-1")
@pytest.mark.parametrize("text", ["language:", ":dutch", "dutch", ""])
def test_a_token_needs_a_key_and_a_value(text: str) -> None:
    """Half a token would silently share its vector with other half tokens."""
    with pytest.raises(ValueError, match="needs a key and a value"):
        Token.of(text)


@pytest.mark.spec("TOKEN-2")
@given(key=st.text(min_size=1).filter(lambda key: ":" not in key), value=st.text(min_size=1))
def test_a_token_reads_back_what_it_writes(key: str, value: str) -> None:
    """Any value survives, also one with colons."""
    token = Token(key=key, value=value)
    assert Token.of(str(token)) == token


@pytest.mark.spec("TOKEN-2")
def test_a_colon_can_be_a_value() -> None:
    """A text can contain a colon, and that is a character like any other."""
    assert Token.of("character::").value == ":"


@pytest.mark.spec("TOKEN-3")
def test_tokens_are_compared_by_what_they_say() -> None:
    """Two tokens that say the same are one, and another feature makes another token."""

    def dutch(polarity: float) -> Token:
        return Token.of("language:dutch", Feature(role=HAS_PROPERTY, token=GERMANIC, polarity=polarity))

    assert len({dutch(1.0), dutch(1.0), dutch(0.5), Token.of("language:dutch")}) == 3


@pytest.mark.spec("TOKEN-4")
def test_a_role_has_the_key_role() -> None:
    """Switching the role and the token by mistake is an error."""
    with pytest.raises(ValueError, match="got 'family:germanic'"):
        Feature(role=GERMANIC, token=HAS_PROPERTY)


@pytest.mark.spec("TOKEN-5")
def test_polarity_and_weight_are_one_unless_declared() -> None:
    """A simple feature needs neither."""
    feature = Feature(role=HAS_PROPERTY, token=GERMANIC)
    assert (feature.polarity, feature.weight) == (1.0, 1.0)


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
        Feature(role=HAS_PROPERTY, token=GERMANIC, weight=weight)
