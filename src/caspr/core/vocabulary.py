"""Gives every symbol a number, with one table for all of them.

Spec: specs/core/vocabulary.md
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from caspr.core.tokens import Token

UNKNOWN = "<unknown>"


@dataclass(frozen=True, order=True, slots=True)
class Symbol:
    """A name and the key it belongs to. The "dutch" of a language is not the "dutch" of a nationality."""

    key: str
    name: str


def key_symbol(token: Token) -> Symbol:
    """Look up a key as a concept, so that a task can ask for it with the same symbol."""
    return Symbol("concept", token.key)


def value_symbol(token: Token) -> Symbol:
    """Look up a value under its key."""
    return Symbol(token.key, token.value)


class Vocabulary:
    """The symbols of a model, each with a number."""

    def __init__(self, symbols: Iterable[Symbol]) -> None:
        """Number the symbols in a fixed order, whatever order they come in."""
        self._numbers = {symbol: number for number, symbol in enumerate(sorted(set(symbols)))}

    @classmethod
    def of(cls, tokens: Iterable[Token]) -> Vocabulary:
        """Collect the symbols of these tokens, and of their features."""
        return cls(symbol for token in set(tokens) for symbol in _symbols(token))

    def __len__(self) -> int:
        """Count the symbols."""
        return len(self._numbers)

    def __iter__(self) -> Iterator[Symbol]:
        """Go through the symbols, in the order of their numbers."""
        return iter(self._numbers)

    def key(self, token: Token) -> int:
        """Return the number of the key of this token."""
        return self._numbers[key_symbol(token)]

    def value(self, token: Token) -> int:
        """Return the number of the value, or that of the unknown value under the same key."""
        for symbol in (value_symbol(token), Symbol(token.key, UNKNOWN)):
            if symbol in self._numbers:
                return self._numbers[symbol]
        msg = f"'{token}' is not in the vocabulary, and neither is '{token.key}:{UNKNOWN}'"
        raise KeyError(msg)


def _symbols(token: Token) -> Iterator[Symbol]:
    yield key_symbol(token)
    yield value_symbol(token)
    for feature in token.features:
        yield from _symbols(feature.role)
        yield from _symbols(feature.token)
