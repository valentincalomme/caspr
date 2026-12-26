"""Reads an experiment from a file, and gives the settings of every run in it.

Spec: specs/experiments/settings.md
"""

import itertools
import json
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError
from pydantic_core import ErrorDetails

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
    word_pairs: Annotated[NoWordPairs | FewWordPairs | RealWordPairs, Field(discriminator="kind")]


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
    projection: Literal["no limit", "tanh"]  # with a tanh, it stays in the range of the targets
    merge: Annotated[IdentitySettings | GatedSettings, Field(discriminator="kind")]


@dataclass(frozen=True, kw_only=True)
class TrainingSettings:
    """How to train."""

    rounds: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    margin: float
    look_every: int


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
    sampler: Annotated[EverythingSettings | FixedMixSettings | AdaptiveSettings, Field(discriminator="kind")]
    training: TrainingSettings
    stop: tuple[Annotated[NothingLeftSettings | LimitSettings, Field(discriminator="kind")], ...]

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
    """Read a file and the files that it uses, and work out all of its runs."""
    try:
        return _experiment(tomllib.loads(path.read_text(encoding="utf-8")), path.parent / "parts")
    except ValueError as error:
        msg = f"{path}: {error}"
        raise ValueError(msg) from error


def _experiment(own: dict[str, object], parts: Path) -> Experiment:
    about: dict[str, object] = {name: own.pop(name) for name in ("name", "answers", "depth") if name in own}
    shared = _used(own.pop("use", []), parts)
    choices = {name: _choices(name, values) for name, values in _leaves(_table(own.pop("vary", {}), "vary"))}
    files = [_used([name], parts) for name in choices.get("use", [])]
    varied = [found for name in choices for found in (_differences(files) if name == "use" else [name])]
    experiment = parse(Experiment, {**about, "varied": varied, "runs": []})
    runs = []
    for values in itertools.product(*choices.values()):
        run = own
        for name, value in zip(choices, values, strict=True):
            for setting, chosen in _leaves(_used([value], parts)) if name == "use" else [(name, value)]:
                run = _with(
                    run, setting.split("."), chosen, f"'{setting}' is varied, so nothing else in this file can give it"
                )
        runs.append(parse(RunSettings, _over(shared, run)))
    return replace(experiment, runs=tuple(runs))


def _choices(name: str, values: object) -> list[object]:
    if not isinstance(values, list) or not values or any(values.count(value) > 1 for value in values):
        msg = f"vary.{name} needs a list of different values, got {values!r}"
        raise ValueError(msg)
    return values


def _used(names: object, parts: Path) -> dict[str, object]:
    """Put the settings of several files together. Two files that give the same setting would hide a choice."""
    together: dict[str, object] = {}
    for name in parse(tuple[str, ...], names, "use"):
        path = parts / f"{name}.toml"
        if not path.is_file():
            msg = f"use: there is no file {path}"
            raise ValueError(msg)
        try:
            table = tomllib.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            msg = f"{path}: {error}"
            raise ValueError(msg) from error
        for setting, value in _leaves(table):
            together = _with(together, setting.split("."), value, f"'{setting}' is in two of the files that are used")
    return together


def _differences(tables: Sequence[Table]) -> list[str]:
    """Return the settings that are not the same in all of these."""
    flat = [dict(_leaves(table)) for table in tables]
    return [
        name
        for name in dict(itertools.chain(*(table.items() for table in flat)))
        if any(name not in table or table[name] != flat[0].get(name) for table in flat)
    ]


def _leaves(table: Table, path: str = "") -> Iterator[tuple[str, object]]:
    for name, value in table.items():
        if isinstance(value, dict):
            yield from _leaves(value, f"{path}{name}.")
        else:
            yield f"{path}{name}", value


def _with(table: Table, path: Sequence[str], value: object, twice: str) -> dict[str, object]:
    """Return a copy with one value added."""
    first, *rest = path
    if rest:
        return {**table, first: _with(_table(table.get(first, {}), first), rest, value, twice)}
    if first in table:
        raise ValueError(twice)
    return {**table, first: value}


def _over(below: Table, above: Table) -> dict[str, object]:
    """Put two tables together. The second one counts where both give a setting."""
    together = {**below, **above}
    for name, value in above.items():
        if isinstance(value, dict) and isinstance(under := below.get(name), dict):
            together[name] = _over(under, value)
    return together


def _table(value: object, where: str) -> dict[str, object]:
    if isinstance(value, dict):
        return value
    msg = f"{where}: should be a table, got {value!r}"
    raise ValueError(msg)


def parse[T](kind: type[T], value: object, where: str = "") -> T:
    """Turn what TOML gives into a dataclass, and refuse everything that doesn't fit exactly."""
    try:
        # As JSON, because only there a list may become a tuple without being loose about the rest
        return TypeAdapter(kind).validate_json(json.dumps(value, default=str), strict=True, extra="forbid")
    except ValidationError as error:
        raise ValueError("; ".join(_problem(value, where, found) for found in error.errors())) from None


def _problem(value: object, where: str, found: ErrorDetails) -> str:
    """Name the place as it is in the file, and say what is wrong."""
    place = where
    for step in found["loc"]:
        if isinstance(value, dict) and step not in value and step == value.get("kind"):
            continue  # Pydantic adds which of several dataclasses it was reading
        place += f"[{step}]" if isinstance(step, int) else f".{step}" if place else step
        inside = dict(enumerate(value)) if isinstance(value, list) else value
        value = inside.get(step) if isinstance(inside, dict) else None
    got = "" if found["type"] in {"missing", "unexpected_keyword_argument", "value_error"} else f", got {value!r}"
    return f"{place}: {found['msg'].removeprefix('Value error, ')}{got}".removeprefix(": ")
