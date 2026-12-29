"""Describes a run in four parts, and reads experiments from files.

Spec: specs/experiments/configuration.md
"""

import itertools
import json
import re
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated, Literal, final

from pydantic import Discriminator, Field, Tag, TypeAdapter, ValidationError
from pydantic_core import ErrorDetails

from caspr.data.records import Language
from caspr.data.splits import Split, SplitPlan
from caspr.data.tasks import Where

AS_NEW, AS_SAVED = "as new", "as checkpoint"  # what Pydantic calls the two ways to give a part
PARTS = ("features", "model", "tasks", "training")

type Table = Mapping[str, object]
type RelationName = Literal["translation", "same kind", "is a"]
type MetricName = Literal["accuracy", "pairs in order"]
type Words = Literal["no", "bare", "certain", "shuffled"]  # no spans, without meaning, with it, or with another one
type ModelPart = Literal["connector", "encoder", "reader", "projector"]


@dataclass(frozen=True, kw_only=True)
class GatedSettings:
    """The merge with groups and gates."""

    kind: Literal["gated"]


@dataclass(frozen=True, kw_only=True)
class UngroupedSettings:
    """The same merge without groups, to compare with."""

    kind: Literal["ungrouped"]


@dataclass(frozen=True, kw_only=True)
class AddedSettings:
    """The merge that adds groups to the token and scales the result to length 1, to compare with."""

    kind: Literal["added"]


type OneMerge = Annotated[GatedSettings | UngroupedSettings | AddedSettings, Field(discriminator="kind")]


@dataclass(frozen=True, kw_only=True)
class FileSettings:
    """A file with features. Without a path, it is the one with this name that CASPr comes with."""

    path: str | None = None
    shuffled: bool = False  # every token gets the features of another one, as a control


@dataclass(frozen=True, kw_only=True)
class FeatureSettings:
    """What is known about tokens, and how it becomes one vector per token."""

    size: int
    levels: int  # how far features of features are followed
    merge: OneMerge
    files: Mapping[str, FileSettings]  # none is fine: then nothing is declared
    words: Words = "no"  # what is declared on the words of a text

    def __post_init__(self) -> None:
        """Refuse a number of levels that would leave out what the files say."""
        if self.levels < 1:
            msg = f"levels has to be at least 1, got {self.levels}"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class SavedFeatureSettings:
    """Embeddings and a merge that were learned earlier. Their size is in the checkpoint.

    Without levels, files or words, those of the checkpoint are used. An answer that is new starts from what is declared
    about it, or from the average of the projections of its training examples.
    """

    checkpoint: str  # the path of a saved model
    new_answers: Literal["declared", "averaged"] = "declared"
    frozen: Literal["no", "known", "all"] = "no"  # with "known", only what is new learns
    levels: int | None = None
    files: Mapping[str, FileSettings] | None = None
    words: Words | None = None


@dataclass(frozen=True, kw_only=True)
class TransformerSettings:
    """A standard transformer encoder."""

    kind: Literal["transformer"]
    layers: int
    heads: int


@dataclass(frozen=True, kw_only=True)
class AttentionSettings:
    """A reader with attention from the tasks to the input."""

    kind: Literal["attention"]
    layers: int
    heads: int


@dataclass(frozen=True, kw_only=True)
class MixedSettings:
    """A reader that mixes a task with what is at its place, instead of giving it a position. To compare with."""

    kind: Literal["mixed"]
    layers: int
    heads: int


type OneReader = Annotated[AttentionSettings | MixedSettings, Field(discriminator="kind")]


@dataclass(frozen=True, kw_only=True)
class ModelSettings:
    """What reads the vectors of the tokens. Its size has nothing to do with that of the features."""

    size: int
    dropout: float
    projection: Literal["tanh", "no limit"]  # with a tanh, it stays in the range of the candidates
    segments: Literal["running on", "numbered", "related"]  # how attention tells segments apart
    encoder: TransformerSettings
    reader: OneReader


@dataclass(frozen=True, kw_only=True)
class SavedModelSettings:
    """A model that was trained earlier. Everything about it is in the checkpoint."""

    checkpoint: str  # the path of a saved model
    frozen: tuple[ModelPart, ...] = ()


def _new_or_saved(value: object) -> str:
    return AS_SAVED if isinstance(value, dict) and "checkpoint" in value else AS_NEW


type OneFeatures = Annotated[
    Annotated[FeatureSettings, Tag(AS_NEW)] | Annotated[SavedFeatureSettings, Tag(AS_SAVED)],
    Discriminator(_new_or_saved),
]
type OneModel = Annotated[
    Annotated[ModelSettings, Tag(AS_NEW)] | Annotated[SavedModelSettings, Tag(AS_SAVED)], Discriminator(_new_or_saved)
]


type Count = int | Literal["all"]
type ChangeName = Literal[
    "shuffled characters",
    "shuffled words",
    "shuffled in words",
    "reversed characters",
    "reversed in words",
    "random characters",
    "random words",
    "typo",
    "dropped word",
]


@dataclass(frozen=True, kw_only=True)
class DataSettings:
    """Where records come from, and which are for training, development and test. That holds for every task on them.

    A record with a text of more than `longest` characters is left out, before the split is made. "all" reads every
    language that the source has, as one dataset.
    """

    source: str
    language: Language | Literal["all"]
    split: SplitPlan
    longest: int | None = None

    def __post_init__(self) -> None:
        """Refuse to leave out everything."""
        if self.longest is not None and self.longest < 1:
            msg = f"longest has to be at least 1, got {self.longest}"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class OnData:
    """What every task on data says: on which, and how many records of each split it uses.

    With 0 records for training, a task is only tested.

    `known` names labels that the model is told, as features of the segments, such as the language. `hidden_keys` names
    what is never declared on the input, because it gives the answer away, such as the `concept` that a word means.
    """

    data: str
    known: tuple[str, ...] = ()
    hidden_keys: tuple[str, ...] = ()
    train_records: Count = "all"
    dev_records: Count = "all"
    test_records: Count = "all"

    def __post_init__(self) -> None:
        """Refuse to test nothing."""
        for split, count in self.records().items():
            least = 0 if split == "train" else 1
            if count != "all" and count < least:
                msg = f"{split}_records has to be at least {least}, got {count}"
                raise ValueError(msg)

    def records(self) -> Mapping[Split, Count]:
        """Return how many records of each split are used."""
        return {"train": self.train_records, "dev": self.dev_records, "test": self.test_records}


@dataclass(frozen=True, kw_only=True)
class RedactSettings:
    """What takes the place of words in training texts: of those with a label of this concept, such as a slot.

    A placeholder that is typed or generic, nothing, or another word with the same label. Every word is replaced with a
    chance of `share`.
    """

    kind: Literal["typed", "generic", "removed", "replaced"]
    concept: str
    share: float


@dataclass(frozen=True, kw_only=True)
class LabelSettings(OnData):
    """Supervised: which value does this concept have? Asked about the whole input, every segment, word or stretch.

    What can be left out is explained at `Task` in `caspr.data.tasks`. "last" hides every segment but the last, as a
    control. `redact` takes words out of the training texts, and never out of others.
    """

    kind: Literal["label"]
    concept: str
    metric: Literal["accuracy"]
    asked_of: Where = "input"
    candidates: tuple[str, ...] = ()
    space: str | None = None
    otherwise: str | None = None
    given_away_by: tuple[str, ...] = ()
    segments: Literal["all", "last"] = "all"
    references: tuple[Literal["word overlap"], ...] = ()  # next to the most common answer. For two segments
    redact: RedactSettings | None = None


@dataclass(frozen=True, kw_only=True)
class RankSettings(OnData):
    """Supervised: which segment comes before which, between a low and a high end."""

    kind: Literal["rank"]
    concept: str
    metric: Literal["pairs in order"]
    low: str
    high: str
    given_away_by: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class OneAtATimeSettings:
    """Every character of a new text sees all before it."""

    kind: Literal["one at a time"]


@dataclass(frozen=True, kw_only=True)
class AllAtOnceSettings:
    """No character of a new text sees another one. `spare` is how many places after the end are asked for as well."""

    kind: Literal["all at once"]
    spare: int


@dataclass(frozen=True, kw_only=True)
class InRoundsSettings:
    """Every round of training hides other characters, which see the rest. How many rounds a text gets later is free."""

    kind: Literal["in rounds"]
    spare: int


type OneProducer = Annotated[OneAtATimeSettings | AllAtOnceSettings | InRoundsSettings, Field(discriminator="kind")]


@dataclass(frozen=True, kw_only=True)
class TextSettings(OnData):
    """Supervised: write a text, in the way of its `producer`. `expects` says what it is like: `language:english`.

    The accuracy is that of single characters, next to the right ones that each may see. `combine` asks for several
    texts: one for every combination of a property from each group, such as each tense with each person. What a record
    doesn't have is not asked.
    """

    kind: Literal["text"]
    concept: str
    metric: Literal["accuracy"]
    producer: OneProducer
    expects: tuple[str, ...] = ()
    combine: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, kw_only=True)
class ChangedSettings(OnData):
    """Self-supervised: whether this change was made to the text."""

    kind: Literal["changed or not"]
    metric: Literal["accuracy"]
    change: ChangeName


@dataclass(frozen=True, kw_only=True)
class HiddenCharacterSettings(OnData):
    """Self-supervised: which character was here."""

    kind: Literal["hidden character"]
    metric: Literal["accuracy"]
    share: float  # of the characters of a text


@dataclass(frozen=True, kw_only=True)
class HiddenWordSettings(OnData):
    """Self-supervised: which word was here, character by character and all at once."""

    kind: Literal["hidden word"]
    metric: Literal["accuracy"]


@dataclass(frozen=True, kw_only=True)
class MissingSpaceSettings(OnData):
    """Self-supervised: whether there was a space after this character."""

    kind: Literal["missing space"]
    metric: Literal["accuracy"]


@dataclass(frozen=True, kw_only=True)
class OrderSettings(OnData):
    """Self-supervised: in which order the segments were, after shuffling them."""

    kind: Literal["order"]
    metric: Literal["pairs in order"]


@final  # so never on data, which `isinstance(task, OnData)` relies on
@dataclass(frozen=True, kw_only=True)
class FewWordSettings:
    """One relation between nine made-up concepts, to try things out."""

    kind: Literal["few words"]
    metric: Literal["accuracy"]
    relation: RelationName


@final
@dataclass(frozen=True, kw_only=True)
class RealWordSettings:
    """One relation between common nouns. The first source in `dutch_from` with Dutch words for a noun decides."""

    kind: Literal["real words"]
    metric: Literal["accuracy"]
    relation: RelationName
    nouns: int
    meaning: Literal["most common", "only"]
    dutch_from: tuple[Literal["conceptnet", "wordnet"], ...]
    at_most: int


@dataclass(frozen=True, kw_only=True)
class EverythingSettings:
    """Every example of every task once per round."""

    kind: Literal["everything"]


@dataclass(frozen=True, kw_only=True)
class MixSettings:
    """Rounds of a number of steps. A task with at least `watch_from` examples keeps `watched` of them apart."""

    steps: int
    watched: int
    watch_from: int


@dataclass(frozen=True, kw_only=True)
class UniformSettings(MixSettings):
    """Every task equally often."""

    kind: Literal["uniform"]


@dataclass(frozen=True, kw_only=True)
class SizeSettings(MixSettings):
    """Large tasks more often: 1 follows the number of examples, 0 ignores it, and 0.5 is in between."""

    kind: Literal["by size"]
    exponent: float


@dataclass(frozen=True, kw_only=True)
class GivenSettings(MixSettings):
    """A weight for every task, by its name."""

    kind: Literal["given"]
    weights: Mapping[str, float]


@dataclass(frozen=True, kw_only=True)
class AdaptiveSettings(MixSettings):
    """More of the tasks whose answers still change. The minimum is a part of an equal share."""

    kind: Literal["adaptive"]
    minimum_share: float


type TaskOnData = (
    LabelSettings
    | RankSettings
    | TextSettings
    | ChangedSettings
    | HiddenCharacterSettings
    | HiddenWordSettings
    | MissingSpaceSettings
    | OrderSettings
)
type OneTask = Annotated[
    LabelSettings
    | RankSettings
    | TextSettings
    | ChangedSettings
    | HiddenCharacterSettings
    | HiddenWordSettings
    | MissingSpaceSettings
    | OrderSettings
    | FewWordSettings
    | RealWordSettings,
    Field(discriminator="kind"),
]
type Mix = UniformSettings | SizeSettings | GivenSettings | AdaptiveSettings


@dataclass(frozen=True, kw_only=True)
class TaskSettings:
    """The data and the tasks on it, by name, and how the tasks are mixed. Tasks about words bring their own data."""

    sampler: Annotated[
        EverythingSettings | UniformSettings | SizeSettings | GivenSettings | AdaptiveSettings,
        Field(discriminator="kind"),
    ]
    data: Mapping[str, DataSettings]
    named: Mapping[str, OneTask]

    def __post_init__(self) -> None:
        """Refuse a run without anything to learn."""
        if not self.named:
            msg = "named needs at least one task"
            raise ValueError(msg)
        for name, task in self.named.items():
            if isinstance(task, OnData) and task.data not in self.data:
                msg = f"the task '{name}' is on data '{task.data}', which is not described"
                raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class NothingLeftSettings:
    """Stop when no training example gives any loss."""

    kind: Literal["nothing left to learn"]


@dataclass(frozen=True, kw_only=True)
class LimitSettings:
    """Stop at a number of examples, characters or hours."""

    kind: Literal["examples", "compute", "hours"]
    limit: float


type OneRule = Annotated[NothingLeftSettings | LimitSettings, Field(discriminator="kind")]


@dataclass(frozen=True, kw_only=True)
class EverySettings:
    """Something that happens every so many rounds."""

    every: int

    def __post_init__(self) -> None:
        """Refuse what can't be counted."""
        if self.every < 1:
            msg = f"every has to be at least 1, got {self.every}"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class LoggingSettings:
    """Where the records of runs are kept."""

    kind: Literal["mlflow"]
    file: str


@dataclass(frozen=True, kw_only=True)
class TrainingSettings:
    """How to train, when to stop, and what to keep along the way."""

    rounds: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    epsilon: float  # from which difference on two distances count as separated
    stop: Mapping[str, OneRule]  # the first one that applies is the reason
    metrics: EverySettings
    checkpoints: EverySettings
    logging: LoggingSettings


@dataclass(frozen=True, kw_only=True)
class RunSettings:
    """Everything that can differ between two runs."""

    seed: int
    features: OneFeatures
    model: OneModel
    tasks: TaskSettings
    training: TrainingSettings

    def __post_init__(self) -> None:
        """Refuse a trained model with other features, because it learned to read only its own."""
        if isinstance(self.model, SavedModelSettings) and (
            not isinstance(self.features, SavedFeatureSettings) or self.features.checkpoint != self.model.checkpoint
        ):
            msg = "a model from a checkpoint needs the features from the same checkpoint"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class Experiment:
    """What a file is for, and its runs. Each run has one label for everything that is swept."""

    name: str
    description: str
    swept: tuple[str, ...]
    labels: tuple[tuple[str, ...], ...]
    runs: tuple[RunSettings, ...]


def read_experiment(path: Path) -> Experiment:
    """Read a file and the files that it names, and work out all of its runs."""
    try:
        return _experiment(_read(path), path.parent)
    except ValueError as error:
        msg = f"{path}: {error}"
        raise ValueError(msg) from error


def _experiment(own: dict[str, object], folder: Path) -> Experiment:
    about: dict[str, object] = {name: own.pop(name) for name in ("name", "description") if name in own}
    override = _table(own.pop("override", {}), "override")
    versions = {
        name: dict(_leaves(_table(version, f"versions.{name}")))
        for name, version in _table(own.pop("versions", {}), "versions").items()
    }
    sweep = dict(_leaves(_table(own.pop("sweep", {}), "sweep")))
    for name, values in sweep.items():
        if not isinstance(values, list) or not values or any(values.count(value) > 1 for value in values):
            msg = f"sweep.{name} needs a list of different values, got {values!r}"
            raise ValueError(msg)
    given = {**dict(_leaves(override)), **dict(_leaves(own))}
    for name in sweep:
        _refuse_double(name, given, "is swept")
        for version in versions.values():
            _refuse_double(name, version, "is swept")
    for version in versions.values():
        for name in version:
            _refuse_double(name, given, "differs per version")
    each = list(itertools.product(versions or [""], *(_list(values) for values in sweep.values())))
    chosen = [versions.get(str(version), {}) | dict(zip(sweep, values, strict=True)) for version, *values in each]
    labels = [[*([version] if versions else []), *map(_label, values)] for version, *values in each]
    swept = [*(["version"] if versions else []), *sweep]
    experiment = parse(Experiment, {**about, "swept": swept, "labels": labels, "runs": []})
    return replace(experiment, runs=tuple(_run(own, override, choice, folder) for choice in chosen))


def _refuse_double(name: str, given: Table, why: str) -> None:
    """Refuse a setting that is given in two ways. A part that is the name of a file can have settings that differ."""
    if any(
        _overlap(name, other) and not (isinstance(value, str) and name.startswith(f"{other}."))
        for other, value in given.items()
    ):
        msg = f"'{name}' {why}, so nothing else in this file can give it"
        raise ValueError(msg)


def _run(own: Table, override: Table, choice: Table, folder: Path) -> RunSettings:
    """Take the files first, then what is overridden, then what is swept."""
    whole = {**own, **{name: value for name, value in choice.items() if "." not in name}}
    for part in PARTS:
        if isinstance(name := whole.get(part), str):
            whole[part] = _read(folder / part / f"{name}.toml")
    run = _over(whole, override)
    for name, value in choice.items():
        if "." in name:
            run = _with(run, name.split("."), value)
    return parse(RunSettings, run)


def _read(path: Path) -> dict[str, object]:
    if not path.is_file():
        msg = f"there is no file {path}"
        raise ValueError(msg)
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        msg = f"{path.name} can't be read: {error}"
        raise ValueError(msg) from error


def _list(values: object) -> list[object]:
    return values if isinstance(values, list) else []


def _label(value: object) -> str:
    """Write a value in one cell of a table."""
    if isinstance(value, dict):
        return ", ".join(_label(inner) for inner in value.values())
    return ", ".join(map(_label, value)) or "none" if isinstance(value, list) else str(value)


def _overlap(one: str, other: str) -> bool:
    """Say whether these are the same setting, or one is a part of the other."""
    return f"{one}.".startswith(f"{other}.") or f"{other}.".startswith(f"{one}.")


def _leaves(table: Table, path: str = "") -> Iterator[tuple[str, object]]:
    for name, value in table.items():
        if isinstance(value, dict):
            yield from _leaves(value, f"{path}{name}.")
        else:
            yield f"{path}{name}", value


def _with(table: Table, path: list[str], value: object) -> dict[str, object]:
    """Return a copy with one value in another place."""
    first, *rest = path
    return {**table, first: _with(_table(table.get(first, {}), first), rest, value) if rest else value}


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
        if isinstance(value, dict) and step not in value and step in {value.get("kind"), AS_NEW, AS_SAVED}:
            continue  # Pydantic adds which of several dataclasses it was reading
        place += f"[{step}]" if isinstance(step, int) else f".{step}" if place else step
        inside = dict(enumerate(value)) if isinstance(value, list) else value
        value = inside.get(step) if isinstance(inside, dict) else None
    got = "" if found["type"] in {"missing", "unexpected_keyword_argument", "value_error"} else f", got {value!r}"
    return f"{place}: {found['msg'].removeprefix('Value error, ')}{got}".removeprefix(": ")


def to_toml(
    settings: RunSettings
    | FeatureSettings
    | SavedFeatureSettings
    | ModelSettings
    | SavedModelSettings
    | TaskSettings
    | TrainingSettings,
) -> str:
    """Write a run or one of its parts, such that it can be read again."""
    return "\n".join(_lines(asdict(settings), "")).strip() + "\n"


def _lines(table: Table, path: str) -> Iterator[str]:
    """Write the values of a table first, because what comes after an inner table would belong to that."""
    for name, value in table.items():
        if not isinstance(value, dict) and value is not None:
            yield f"{_key(name)} = {_written(value)}"
    for name, value in table.items():
        if isinstance(value, dict):
            inner = f"{path}{_key(name)}"
            yield from ("", f"[{inner}]", *_lines(value, f"{inner}."))


def _key(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else _written(name)


def _written(value: object) -> str:
    """Write it as JSON, which is also TOML, apart from one character that has to be escaped."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
