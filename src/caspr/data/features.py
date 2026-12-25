"""Looks up what is known about tokens, and declares it on a request.

Spec: specs/data/features.md
"""

import random
import tomllib
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from caspr.core.requests import Example, PlacedToken, Request
from caspr.core.tokens import Feature, Token

FIELDS = {"role", "token", "polarity", "weight"}
KNOWN = Path(__file__).parent / "known"


class FeatureSource(Protocol):
    """Says what is known about a token."""

    def features(self, token: Token, /) -> tuple[Feature, ...]:
        """Return the features of this token, which have no features themselves. None is fine."""


class DeclaredFeatures:
    """What was declared, by token. A token is found by its key and value."""

    def __init__(self, table: Mapping[Token, tuple[Feature, ...]]) -> None:
        """Take the table as it is."""
        self.table = {_bare(token): features for token, features in table.items()}

    def features(self, token: Token, /) -> tuple[Feature, ...]:
        """Look the token up."""
        return self.table.get(_bare(token), ())

    def tokens(self) -> Iterator[Token]:
        """Every token with its features. A vocabulary needs them, also those that don't occur in training."""
        return (replace(token, features=features) for token, features in self.table.items())

    def __or__(self, other: DeclaredFeatures) -> DeclaredFeatures:
        """Combine two sources. What the second one says about a token replaces what the first one says."""
        return DeclaredFeatures({**self.table, **other.table})


def read_features(*paths: Path) -> DeclaredFeatures:
    """Read TOML files with a list of features per token. A feature that is only a text is a `has_property`."""
    table: dict[Token, tuple[Feature, ...]] = {}
    for path in paths:
        for name, features in tomllib.loads(path.read_text(encoding="utf-8")).items():
            token = Token.of(name)
            if token in table:
                msg = f"'{name}' in {path} was already described in another file"
                raise ValueError(msg)
            table[token] = tuple(_read_feature(name, entry) for entry in features)
    return DeclaredFeatures(table)


def default_features() -> DeclaredFeatures:
    """Read what CASPr knows from the start."""
    return read_features(*sorted(KNOWN.glob("*.toml")))


def shuffle_features(declared: DeclaredFeatures, *, seed: int) -> DeclaredFeatures:
    """Swap features between tokens with the same key: the control of experiment A."""
    by_key: defaultdict[str, list[Token]] = defaultdict(list)
    for token in sorted(declared.table, key=str):
        by_key[token.key].append(token)
    table: dict[Token, tuple[Feature, ...]] = {}
    for key, tokens in by_key.items():
        if len(tokens) == 1:
            msg = f"'{tokens[0]}' is the only token with the key '{key}', so its features can't be shuffled"
            raise ValueError(msg)
        random.Random(f"{seed}/{key}").shuffle(tokens)  # noqa: S311, this is not about security
        givers = [*tokens[1:], tokens[0]]  # everyone gets the features of the next, so nobody gets their own
        table |= {token: declared.table[giver] for token, giver in zip(tokens, givers, strict=True)}
    return DeclaredFeatures(table)


@dataclass(frozen=True, kw_only=True)
class Declare:
    """Declares features on requests and examples: the defaults, those of another source, or none."""

    source: FeatureSource | None = field(default_factory=default_features)
    levels: int
    hidden_roles: frozenset[Token] = frozenset()
    _done: dict[tuple[Token, frozenset[str], int], Token] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def request(self, request: Request) -> Request:
        """Declare features on every token, but never the answer on the input."""
        answers = frozenset(candidate.key for candidate in request.candidates)
        return replace(
            request,
            input=replace(request.input, tokens=tuple(self._place(token, answers) for token in request.input.tokens)),
            task=self._place(request.task, frozenset()),
            candidates=tuple(self._token(candidate, frozenset(), self.levels) for candidate in request.candidates),
        )

    def example(self, example: Example) -> Example:
        """Do the same, and keep the right answer."""
        request = self.request(example.request)
        return replace(
            example, request=request, answer=request.candidates[example.request.candidates.index(example.answer)]
        )

    def _place(self, placed: PlacedToken, hidden_keys: frozenset[str]) -> PlacedToken:
        return replace(placed, token=self._token(placed.token, hidden_keys, self.levels))

    def _token(self, token: Token, hidden_keys: frozenset[str], levels: int) -> Token:
        """Remember every result, because a text repeats its letters all the time."""
        asked = token, hidden_keys, levels
        if asked not in self._done:
            self._done[asked] = self._look_up(token, hidden_keys, levels)
        return self._done[asked]

    def _look_up(self, token: Token, hidden_keys: frozenset[str], levels: int) -> Token:
        known = self.source.features(token) if self.source and levels else ()
        return replace(
            token,
            features=tuple(
                replace(feature, token=self._token(feature.token, hidden_keys, max(levels - 1, 0)))
                for feature in dict.fromkeys((*token.features, *known))
                if feature.role not in self.hidden_roles and feature.token.key not in hidden_keys
            ),
        )


def _read_feature(name: str, entry: str | Mapping[str, str | float]) -> Feature:
    if isinstance(entry, str):  # the short form
        entry = {"role": "has_property", "token": entry}
    if not {"role", "token"} <= entry.keys() <= FIELDS:
        msg = f"a feature of '{name}' needs a role and a token, and can have a polarity and a weight, got {dict(entry)}"
        raise ValueError(msg)
    if entry["token"] == name:
        msg = f"'{name}' has itself as a feature"
        raise ValueError(msg)
    return Feature(
        role=Token(key="role", value=str(entry["role"])),
        token=Token.of(str(entry["token"])),
        polarity=float(entry.get("polarity", 1.0)),
        weight=float(entry.get("weight", 1.0)),
    )


def _bare(token: Token) -> Token:
    return Token(key=token.key, value=token.value)
