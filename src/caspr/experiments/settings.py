"""Reads an experiment from a file, and gives the settings of every run in it.

Spec: specs/experiments/settings.md
"""

import itertools
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Literal, Never, TypeAliasType, cast, get_args, get_origin, get_type_hints

from caspr.data.pairs import Language

type Table = Mapping[str, object]
type WordTask = Literal["translation", "same kind", "is a"]


@dataclass(frozen=True, kw_only=True)
class NoWordPairs:
    """Entailment only."""

    kind: Literal["none"]


@dataclass(frozen=True, kw_only=True)
class FewWordPairs:
    """Tasks about nine made-up concepts, to try things out."""

    kind: Literal["few words"]
    tasks: tuple[WordTask, ...]


@dataclass(frozen=True, kw_only=True)
class RealWordPairs:
    """Tasks about common nouns. The first source in `dutch_from` that has Dutch words for a noun decides."""

    kind: Literal["real words"]
    tasks: tuple[WordTask, ...]
    nouns: int
    meaning: Literal["most common", "only"]
    dutch_from: tuple[Literal["conceptnet", "wordnet"], ...]
    at_most: int


@dataclass(frozen=True, kw_only=True)
class FeatureSettings:
    """What is declared about tokens: nothing, what CASPr knows by default, or the same facts swapped as a control."""

    kind: Literal["none", "default", "shuffled"]
    levels: int  # how far features of features are followed


@dataclass(frozen=True, kw_only=True)
class DataSettings:
    """Which texts, and how much of them the model sees."""

    language: Language
    segments: Literal["all", "last"]
    features: FeatureSettings
    word_pairs: NoWordPairs | FewWordPairs | RealWordPairs


@dataclass(frozen=True, kw_only=True)
class IdentitySettings:
    """The merge without features."""

    kind: Literal["identity"]


@dataclass(frozen=True, kw_only=True)
class GatedSettings:
    """The merge with groups and gates."""

    kind: Literal["gated"]


@dataclass(frozen=True, kw_only=True)
class ModelSettings:
    """The parts of the model, and their sizes."""

    size: int
    layers: int
    reader_layers: int
    heads: int
    dropout: float
    merge: IdentitySettings | GatedSettings


@dataclass(frozen=True, kw_only=True)
class TrainingSettings:
    """How to train."""

    rounds: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    margin: float
    look_every: int
    unknown_share: float  # of the tokens in an input, whose value is made unknown


@dataclass(frozen=True, kw_only=True)
class EverythingSettings:
    """Every example of every task once per round."""

    kind: Literal["everything"]


@dataclass(frozen=True, kw_only=True)
class FixedMixSettings:
    """Shares that never change. A task with at least `watch_from` examples keeps `watched` of them apart."""

    kind: Literal["uniform", "by size"]
    steps: int
    watched: int
    watch_from: int


@dataclass(frozen=True, kw_only=True)
class AdaptiveSettings:
    """More of the tasks whose answers still change. The minimum is a part of an equal share."""

    kind: Literal["adaptive"]
    steps: int
    watched: int
    watch_from: int
    minimum_share: float


@dataclass(frozen=True, kw_only=True)
class NothingLeftSettings:
    """Stop when no training example gives any loss."""

    kind: Literal["nothing left to learn"]


@dataclass(frozen=True, kw_only=True)
class LimitSettings:
    """Stop at a number of examples, characters or hours."""

    kind: Literal["examples", "compute", "hours"]
    limit: float


@dataclass(frozen=True, kw_only=True)
class RunSettings:
    """Everything that can differ between two runs."""

    seed: int
    data: DataSettings
    model: ModelSettings
    sampler: EverythingSettings | FixedMixSettings | AdaptiveSettings
    training: TrainingSettings
    stop: tuple[NothingLeftSettings | LimitSettings, ...]

    def __post_init__(self) -> None:
        """Refuse features that no part of the model can use."""
        if self.data.features.kind != "none" and isinstance(self.model.merge, IdentitySettings):
            msg = f"data.features is '{self.data.features.kind}', and that needs model.merge of the kind 'gated'"
            raise ValueError(msg)
        if self.data.features.levels < 1:
            msg = f"data.features.levels has to be at least 1, got {self.data.features.levels}"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class Experiment:
    """A file with settings: what it is for, and its runs."""

    name: str
    answers: Literal["RQ1", "RQ2", "RQ3", "RQ4", "nothing"]
    depth: Literal["full", "medium", "short"]
    varied: tuple[str, ...]
    runs: tuple[RunSettings, ...]


def read_experiment(path: Path) -> Experiment:
    """Read a file, and work out all of its runs."""
    try:
        return _experiment(tomllib.loads(path.read_text(encoding="utf-8")))
    except ValueError as error:
        msg = f"{path}: {error}"
        raise ValueError(msg) from error


def _experiment(table: dict[str, object]) -> Experiment:
    about: dict[str, object] = {name: table.pop(name) for name in ("name", "answers", "depth") if name in table}
    varied = dict(_leaves(_table(table.pop("vary", {}), "vary")))
    for name, values in varied.items():
        if not isinstance(values, list) or not values or any(values.count(value) > 1 for value in values):
            msg = f"vary.{name} needs a list of different values, got {values!r}"
            raise ValueError(msg)
    runs = []
    for values in itertools.product(*(cast("list[object]", values) for values in varied.values())):
        run = table
        for name, value in zip(varied, values, strict=True):
            run = _with(run, name.split("."), value)
        runs.append(run)
    whole: dict[str, object] = {**about, "varied": list(varied), "runs": runs}
    return parse(Experiment, whole, "")


def _leaves(table: Table, path: str = "") -> Iterator[tuple[str, object]]:
    for name, value in table.items():
        if isinstance(value, dict):
            yield from _leaves(value, f"{path}{name}.")
        else:
            yield f"{path}{name}", value


def _with(table: dict[str, object], path: Sequence[str], value: object) -> dict[str, object]:
    """Return a copy with one value added."""
    first, *rest = path
    if rest:
        return {**table, first: _with(_table(table.get(first, {}), first), rest, value)}
    if first in table:
        msg = f"'{first}' is varied, so it can't have a fixed value as well"
        raise ValueError(msg)
    return {**table, first: value}


def _table(value: object, where: str) -> dict[str, object]:
    return value if isinstance(value, dict) else _refuse(value, where, "a table")


def parse[T](kind: type[T], value: object, where: str) -> T:
    """Turn what TOML gives into a dataclass, and refuse everything that doesn't fit exactly."""
    return cast("T", _parse(kind, value, where))


def _parse(kind: object, value: object, where: str) -> object:
    if isinstance(kind, TypeAliasType):
        return _parse(kind.__value__, value, where)
    if get_origin(kind) is tuple:
        items = value if isinstance(value, list) else _refuse(value, where, "a list")
        return tuple(_parse(get_args(kind)[0], item, f"{where}[{place}]") for place, item in enumerate(items))
    if options := [option for option in get_args(kind) if is_dataclass(option)]:
        return _parse_table(_option(options, _table(value, where), where), _table(value, where), where)
    if isinstance(kind, type) and is_dataclass(kind):
        return _parse_table(kind, _table(value, where), where)
    return _parse_simple(kind, value, where)


def _parse_simple(kind: object, value: object, where: str) -> object:
    if get_origin(kind) is Literal:
        if isinstance(value, str) and value in get_args(kind):
            return value
        _refuse(value, where, f"one of {', '.join(map(repr, get_args(kind)))}")
    if kind is float and type(value) is int:
        return float(value)
    return value if type(value) is kind else _refuse(value, where, f"of type {getattr(kind, '__name__', kind)}")


def _option(options: Sequence[object], table: Table, where: str) -> type:
    """Find the dataclass with this kind."""
    by_kind = {name: option for option in options for name in get_args(get_type_hints(option)["kind"])}
    found = by_kind.get(str(table.get("kind")))
    return cast("type", found) if found else _refuse(dict(table), where, f"of a kind: {', '.join(map(repr, by_kind))}")


def _refuse(value: object, where: str, expected: str) -> Never:
    msg = f"{where} has to be {expected}, got {value!r}"
    raise ValueError(msg)


def _parse_table(kind: type, table: Table, where: str) -> object:
    names = {field.name for field in fields(kind)}
    prefix = f"{where}." if where else ""
    for problem, wrong in (("missing", names - set(table)), ("unknown", set(table) - names)):
        if wrong:
            msg = f"{problem}: {', '.join(prefix + name for name in sorted(wrong))}"
            raise ValueError(msg)
    hints = get_type_hints(kind)
    return kind(**{name: _parse(hints[name], value, prefix + name) for name, value in table.items()})
