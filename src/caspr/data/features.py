"""Looks up what is known about tokens, and declares it on a request.

Spec: specs/data/features.md
"""

import random
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from caspr.core.requests import Example, Input, NewText, PlacedToken, Ranked, Request, Target
from caspr.core.tokens import Feature, Features, Token, Weighted

FIELDS = {"role", "token", "polarity", "weight"}
KNOWN = Path(__file__).parent / "known"


class FeatureSource(Protocol):
    """Says what is known about a token."""

    def features(self, token: Token, /) -> tuple[Weighted, ...]:
        """Return the features of this token, which have no features themselves. None is fine."""


class AddSpans(Protocol):
    """Places more tokens on an input, such as one on every word."""

    def __call__(self, text: Input, /) -> Input:
        """Return the input with the spans. Everything that was there stays."""

    def report(self, inputs: Iterable[Input], /) -> str:
        """Say in one line what was found."""


class DeclaredFeatures:
    """What was declared, by token. A token is found by its key and value."""

    def __init__(self, table: Mapping[Token, Features]) -> None:
        """Take the features of every token, written in any way that a token takes them."""
        self.table = {_bare(token): token.with_features(features).features for token, features in table.items()}

    def features(self, token: Token, /) -> tuple[Weighted, ...]:
        """Look the token up."""
        return self.table.get(_bare(token), ())

    def __or__(self, other: DeclaredFeatures) -> DeclaredFeatures:
        """Combine two sources. What the second one says about a token replaces what the first one says."""
        return DeclaredFeatures({**self.table, **other.table})


def read_features(*paths: Path) -> DeclaredFeatures:
    """Read TOML files with a list of features per token. A feature that is only a text is a `has_property`."""
    table: dict[Token, tuple[Weighted, ...]] = {}
    for path in paths:
        for name, features in tomllib.loads(path.read_text(encoding="utf-8")).items():
            token = Token(name)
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
    table: dict[Token, tuple[Weighted, ...]] = {}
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
    """Declares features on requests and examples: the defaults, those of another source, or none.

    What gives the answer away can be hidden: roles everywhere, and keys only on the input. `words` adds a span to every
    word of an input.
    """

    source: FeatureSource | None = field(default_factory=default_features)
    levels: int
    hidden_roles: frozenset[Token] = frozenset()
    hidden_keys: frozenset[str] = frozenset()
    words: AddSpans | None = None
    _done: dict[tuple[Token, frozenset[str], int], Token] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def token(self, token: Token) -> Token:
        """Declare features on one token, to look at it or to write it out."""
        return self._token(token, frozenset(), self.levels)

    def request(self, request: Request) -> Request:
        """Declare features on every token, but never the answer on the input."""
        return replace(
            request,
            input=self._input(request.input, _keys(request.candidates)),
            task=self._place(request.task, frozenset()),
            candidates=tuple(map(self.token, request.candidates)),
            written=self._written(request.written, {}),
        )

    def new_text(self, text: NewText) -> NewText:
        """Do the same for a text that has to be written. What a producer writes is chosen from the candidates."""
        return NewText(
            input=self._input(text.input, _keys(text.candidates)),
            task=self.token(text.task),
            candidates=tuple(map(self.token, text.candidates)),
        )

    def example(self, example: Example) -> Example:
        """Do the same for everything that is asked, and keep the right answers."""
        answers = _keys(token for target in example.targets for token in target.candidates)
        once: dict[int, PlacedToken] = {}
        targets = tuple(self._target(target, once) for target in example.targets)
        return Example(input=self._input(example.input, answers), targets=targets)

    def _input(self, text: Input, answers: frozenset[str]) -> Input:
        text = text if self.words is None else self.words(text)
        return replace(text, tokens=tuple(self._place(placed, answers | self.hidden_keys) for placed in text.tokens))

    def _target(self, target: Target, once: dict[int, PlacedToken]) -> Target:
        right = target.right
        if isinstance(right, Ranked):
            then = tuple(tuple(map(self.token, group)) for group in right.then)
            right = Ranked(answer=self.token(right.answer), then=then)
        candidates = tuple(map(self.token, target.candidates))
        return Target(
            task=self._place(target.task, frozenset()),
            candidates=candidates,
            right=right,
            written=self._written(target.written, once),
        )

    def _written(self, written: tuple[PlacedToken, ...], once: dict[int, PlacedToken]) -> tuple[PlacedToken, ...]:
        """Declare features on what is written. Many targets see the same characters, which stay the same objects."""
        for placed in written:
            if id(placed) not in once:
                once[id(placed)] = self._place(placed, frozenset())
        return tuple(once[id(placed)] for placed in written)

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
        return token.with_features(
            [
                (replace(feature, token=self._token(feature.token, hidden_keys, max(levels - 1, 0))), weight)
                for feature, weight in dict.fromkeys((*token.features, *known))
                if feature.role not in self.hidden_roles and feature.token.key not in hidden_keys
            ]
        )


def _read_feature(name: str, entry: str | Mapping[str, str | float]) -> Weighted:
    if isinstance(entry, str):  # the short form
        entry = {"role": "has_property", "token": entry}
    if not {"role", "token"} <= entry.keys() <= FIELDS:
        msg = f"a feature of '{name}' needs a role and a token, and can have a polarity and a weight, got {dict(entry)}"
        raise ValueError(msg)
    if entry["token"] == name:
        msg = f"'{name}' has itself as a feature"
        raise ValueError(msg)
    role, token = Token(role=str(entry["role"])), Token(str(entry["token"]))
    feature = Feature(token, role=role, polarity=float(entry.get("polarity", 1.0)))
    return Weighted(feature, float(entry.get("weight", 1.0)))


def _keys(tokens: Iterable[Token]) -> frozenset[str]:
    return frozenset(token.key for token in tokens)


def _bare(token: Token) -> Token:
    return token.with_features(())
