"""Gives every symbol a number, with one table for all of them.

Spec: specs/core/vocabulary.md
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from caspr.core.tokens import Token


@dataclass(frozen=True, order=True, slots=True)
class Symbol:
    """A name and the key it belongs to. The "dutch" of a language is not the "dutch" of a nationality."""

    key: str
    name: str


def unknown_symbol(key: str) -> Symbol:
    """Stand for everything new under a key. A new key is a new concept."""
    return Symbol(key, "<unknown>")


def key_symbol(token: Token) -> Symbol:
    """Look up a key as a concept, so that a task can ask for it with the same symbol."""
    return Symbol("concept", token.key)


def value_symbol(token: Token) -> Symbol:
    """Look up a value under its key."""
    return Symbol(token.key, token.value)


def symbols_of(tokens: Iterable[Token]) -> list[Symbol]:
    """Collect the symbols of these tokens and of their features, in a fixed order."""
    return sorted({symbol for token in set(tokens) for symbol in _symbols(token)})


class Vocabulary:
    """The symbols of a model, each with a number. Every key has one for what is unknown, so no token is refused.

    It belongs to one model, because the number of a symbol is its row in the table of that model.
    """

    def __init__(self, symbols: Iterable[Symbol]) -> None:
        """Number the symbols in the order they come in."""
        self._numbers = {unknown_symbol("concept"): 0}
        self.add(symbols)

    @classmethod
    def of(cls, tokens: Iterable[Token]) -> Vocabulary:
        """Number the symbols of these tokens and of their features, whatever order they come in."""
        return cls(symbols_of(tokens))

    def __len__(self) -> int:
        """Count the symbols, with the unknown ones."""
        return len(self._numbers)

    def __iter__(self) -> Iterator[Symbol]:
        """Go through the symbols, in the order of their numbers."""
        return iter(self._numbers)

    def add(self, symbols: Iterable[Symbol]) -> list[int]:
        """Give new symbols the next numbers. Return for each of them the number that stood for it until now."""
        wanted = dict.fromkeys(each for symbol in symbols for each in (unknown_symbol(symbol.key), symbol))
        new = [symbol for symbol in wanted if symbol not in self._numbers]
        before = [self._number(symbol) for symbol in new]
        self._numbers.update({symbol: number for number, symbol in enumerate(new, start=len(self))})
        return before

    def key(self, token: Token) -> int:
        """Return the number of the key of this token, or of an unknown key."""
        return self._number(key_symbol(token))

    def value(self, token: Token) -> int:
        """Return the number of the value, or of an unknown value under the same key."""
        return self._number(value_symbol(token))

    def unknown(self, token: Token) -> int:
        """Return the number that a new value with the key of this token gets."""
        return self._number(unknown_symbol(token.key))

    def _number(self, symbol: Symbol) -> int:
        """Look for the symbol, then for what is unknown under its key. A new key has neither."""
        for known in (symbol, unknown_symbol(symbol.key)):
            if known in self._numbers:
                return self._numbers[known]
        return self._numbers[unknown_symbol("concept")]


def _symbols(token: Token) -> Iterator[Symbol]:
    yield key_symbol(token)
    yield value_symbol(token)
    for feature in token.features:
        yield from _symbols(feature.role)
        yield from _symbols(feature.token)
