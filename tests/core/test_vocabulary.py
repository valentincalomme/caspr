"""Tests of the vocabulary."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import ROWS, Symbol, Vocabulary, symbols_of, unknown_symbol

DUTCH = Token.of("language:dutch")


@pytest.mark.spec("VOCABULARY-1")
def test_the_same_word_under_another_key_is_another_symbol() -> None:
    """That the two are related is something to declare, not to assume. Thesis: 3.1.1."""
    nationality = Token.of("nationality:dutch")
    vocabulary = Vocabulary.of([DUTCH, nationality])
    assert vocabulary.value(DUTCH) != vocabulary.value(nationality)
    assert len(vocabulary) == 7  # two keys, two values, and an unknown one for concepts and for each key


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


def row(number: int) -> int:
    """The row that a number points to."""
    return number % ROWS


@pytest.mark.spec("VOCABULARY-6")
def test_every_key_has_a_row_for_what_is_unknown() -> None:
    """A new language is not the same kind of thing as a new letter."""
    vocabulary = Vocabulary.of([DUTCH, Token.of("character:a")])
    rows = {row(vocabulary.value(Token.of(new))) for new in ("language:german", "language:french")}
    assert rows == {list(vocabulary).index(unknown_symbol("language"))}
    assert row(vocabulary.value(Token.of("character:b"))) == list(vocabulary).index(unknown_symbol("character"))
    assert vocabulary.knows(DUTCH)
    assert not vocabulary.knows(Token.of("language:german"))


@pytest.mark.spec("VOCABULARY-7")
def test_a_new_key_is_a_new_concept() -> None:
    """Nothing is known about any weather, so its value is unknown in the same way."""
    vocabulary = Vocabulary.of([DUTCH])
    rain, weather = Token.of("weather:rain"), Token.of("concept:weather")
    assert vocabulary.key(Token.of("language:german")) == vocabulary.key(DUTCH)
    assert vocabulary.key(rain) == vocabulary.value(weather) != vocabulary.value(rain)
    unknown_concept = list(vocabulary).index(unknown_symbol("concept"))
    assert row(vocabulary.key(rain)) == row(vocabulary.value(rain)) == unknown_concept


@pytest.mark.spec("VOCABULARY-9")
def test_unknown_symbols_can_be_told_apart() -> None:
    """Nobody said what Spanish and Portuguese are, but they are two languages. Always the same two numbers."""
    first, second = (Vocabulary.of(known) for known in ([DUTCH], [DUTCH, Token.of("character:a")]))
    spanish, portuguese = Token.of("language:spanish"), Token.of("language:portuguese")
    assert first.value(spanish) != first.value(portuguese)
    assert first.value(spanish) == first.value(Token.of("language:spanish"))
    assert first.value(spanish) // ROWS == second.value(spanish) // ROWS != 0
    assert first.value(DUTCH) // ROWS == 0


@pytest.mark.spec("VOCABULARY-8")
def test_new_symbols_get_the_next_rows() -> None:
    """The others keep theirs. What comes back is the number that each had before."""
    vocabulary = Vocabulary.of([DUTCH])
    before = list(vocabulary)
    spanish, rain = Token.of("language:spanish"), Token.of("weather:rain")
    as_unknown = vocabulary.value(spanish)
    assert vocabulary.add(symbols_of([DUTCH, spanish])) == [as_unknown]
    assert vocabulary.value(spanish) == len(before)
    key, value = vocabulary.key(rain), vocabulary.value(rain)
    added = vocabulary.add(symbols_of([rain]))
    assert len(added) == 3  # the key, "rain", and any other weather
    assert {key, value} < set(added)
    assert list(vocabulary)[: len(before)] == before
    assert vocabulary.add(symbols_of([DUTCH, spanish, rain])) == []


@pytest.mark.spec("VOCABULARY-8")
def test_the_same_numbers_after_writing_the_symbols_down() -> None:
    """Also if some were added later, and the order is not that of a new vocabulary."""
    vocabulary = Vocabulary.of([DUTCH])
    vocabulary.add(symbols_of([Token.of("weather:rain")]))
    vocabulary.add(symbols_of([Token.of("character:a")]))
    assert list(Vocabulary(vocabulary)) == list(vocabulary)


@pytest.mark.spec("VOCABULARY-10")
def test_every_known_symbol_belongs_to_the_unknown_one_of_its_key() -> None:
    """Dutch belongs to the unknown language, and the key "language" to the unknown concept."""
    vocabulary = Vocabulary.of([DUTCH])
    rows = {symbol: number for number, symbol in enumerate(vocabulary)}
    assert vocabulary.unknown_rows() == {
        vocabulary.value(DUTCH): rows[unknown_symbol("language")],
        vocabulary.key(DUTCH): rows[unknown_symbol("concept")],
    }


def test_an_empty_vocabulary_knows_that_there_are_concepts() -> None:
    """So there is a number for everything, whatever a vocabulary is made from."""
    assert list(Vocabulary()) == [unknown_symbol("concept")] == [Symbol("concept", "<unknown>")]
