"""Tests of the vocabulary."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import UNKNOWN, Vocabulary

DUTCH = Token.of("language:dutch")


@pytest.mark.spec("VOCABULARY-1")
def test_the_same_word_under_another_key_is_another_symbol() -> None:
    """That the two are related is something to declare, not to assume. Thesis: 3.1.1."""
    nationality = Token.of("nationality:dutch")
    vocabulary = Vocabulary.of([DUTCH, nationality])
    assert vocabulary.value(DUTCH) != vocabulary.value(nationality)
    assert len(vocabulary) == 5  # with the unknown one


@pytest.mark.spec("VOCABULARY-2")
def test_a_key_is_the_value_of_a_concept() -> None:
    """A task that asks for a language uses what was learned from all languages."""
    language = Token.of("concept:language")
    vocabulary = Vocabulary.of([DUTCH, language])
    assert vocabulary.key(DUTCH) == vocabulary.value(language)


@pytest.mark.spec("VOCABULARY-3")
@given(order=st.permutations([Token.of(f"character:{character}") for character in "a dog"]))
def test_the_order_of_the_tokens_does_not_matter(order: list[Token]) -> None:
    """Otherwise the same seed would give other vectors after shuffling the data."""
    ours, sorted_first = Vocabulary.of(order), Vocabulary.of(sorted(order, key=str))
    assert [ours.value(token) for token in order] == [sorted_first.value(token) for token in order]


@pytest.mark.spec("VOCABULARY-4")
def test_features_of_features_are_included() -> None:
    """Dutch is Germanic, and Germanic is part of Indo-European. Thesis: 3.2.4."""
    has_property, part_of = Token.of("role:has_property"), Token.of("role:part_of")
    indo_european = Token.of("family:indo_european")
    germanic = Token.of("family:germanic", Feature(role=part_of, token=indo_european))
    dutch = Token.of("language:dutch", Feature(role=has_property, token=germanic))
    vocabulary = Vocabulary.of([dutch])
    numbers = {vocabulary.value(token) for token in (dutch, germanic, indo_european, has_property, part_of)}
    assert len(numbers) == 5


@pytest.mark.spec("VOCABULARY-6")
@pytest.mark.parametrize("new", ["language:german", "weather:rain", "role:sounds_like"])
def test_something_new_is_never_an_error(new: str) -> None:
    """A new value, a new key with a new value, and a new role all use the one place that is always there."""
    vocabulary = Vocabulary.of([DUTCH, Token.of("role:has_property")])
    assert vocabulary.value(Token.of(new)) == vocabulary.unknown
    assert vocabulary.unknown not in {vocabulary.value(DUTCH), vocabulary.key(DUTCH)}


@pytest.mark.spec("VOCABULARY-7")
def test_what_is_known_about_something_new_is_kept() -> None:
    """German is new, but that it is a language is not. A key that is new is unknown as well."""
    vocabulary = Vocabulary.of([DUTCH])
    assert vocabulary.key(Token.of("language:german")) == vocabulary.key(DUTCH)
    assert vocabulary.key(Token.of("weather:rain")) == vocabulary.unknown


def test_an_empty_vocabulary_has_the_unknown_symbol() -> None:
    """So it is there whatever a vocabulary is made from, and only once."""
    assert list(Vocabulary([])) == list(Vocabulary([UNKNOWN])) == [UNKNOWN]
