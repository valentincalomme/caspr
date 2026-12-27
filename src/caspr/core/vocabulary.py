"""Gives every symbol a number, with one table for all of them.

Spec: specs/core/vocabulary.md
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import blake2b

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


ROWS = 2**24  # more than a table will ever have. A number is a row, plus this many for which unknown symbol it is


class Vocabulary:
    """The symbols of a model, each with a number. Nothing is refused: a new symbol has a number too.

    The number of a symbol is its row in the table, so a vocabulary belongs to one model. A new symbol uses the row of
    what is unknown under its key. Its number also says which one it is, because two unknown languages differ.
    """

    def __init__(self, symbols: Iterable[Symbol] = ()) -> None:
        """Number the symbols in the order they come in. Start without any to let training add them."""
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
        """Give new symbols the next rows. Return for each of them the number that it had until now."""
        wanted = dict.fromkeys(each for symbol in symbols for each in (unknown_symbol(symbol.key), symbol))
        new = [symbol for symbol in wanted if symbol not in self._numbers]
        before = [self._number(symbol) for symbol in new]
        self._numbers.update({symbol: number for number, symbol in enumerate(new, start=len(self))})
        return before

    def key(self, token: Token) -> int:
        """Return the number of the key of this token."""
        return self._number(key_symbol(token))

    def value(self, token: Token) -> int:
        """Return the number of the value."""
        return self._number(value_symbol(token))

    def knows(self, token: Token) -> bool:
        """Say whether the value has a row of its own."""
        return value_symbol(token) in self._numbers

    def unknown_rows(self) -> dict[int, int]:
        """Return for the row of every known symbol which row stands for the unknown ones under the same key."""
        unknown = {symbol: self._numbers[unknown_symbol(symbol.key)] for symbol in self._numbers}
        return {self._numbers[symbol]: row for symbol, row in unknown.items() if self._numbers[symbol] != row}

    def _number(self, symbol: Symbol) -> int:
        """Look for the symbol, then for what is unknown under its key. A new key is an unknown concept."""
        if symbol in self._numbers:
            return self._numbers[symbol]
        unknown = unknown_symbol(symbol.key)
        return self._numbers.get(unknown, self._numbers[unknown_symbol("concept")]) + ROWS * _which(symbol)


def _which(symbol: Symbol) -> int:
    """Make a number from the name, the same on every computer. Two names practically never get the same one."""
    return 1 + int.from_bytes(blake2b(f"{symbol.key}\n{symbol.name}".encode(), digest_size=4).digest())


def _symbols(token: Token) -> Iterator[Symbol]:
    yield key_symbol(token)
    yield value_symbol(token)
    for feature, _ in token.features:
        yield from _symbols(feature.role)
        yield from _symbols(feature.token)
