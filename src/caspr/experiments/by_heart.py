"""Checks whether every task can be learned by heart, for each dataset and language by itself.

  uv run python -m caspr.experiments.by_heart experiments/by_heart.toml
  uv run python -m caspr.experiments.by_heart experiments/by_heart.toml --only massive/nl

It reads the data, makes the examples, declares features, and trains one model on 32 samples until it knows them. That
shows that all the parts work. It says nothing about how well a task is learned.

Spec: specs/experiments/by_heart.md
"""

import argparse
import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil
from pathlib import Path
from typing import override

from caspr.core.requests import Example, Input, PlacedToken, Ranked
from caspr.data.chains import Chain
from caspr.data.records import Dataset
from caspr.data.tasks import END
from caspr.experiments.build import build_annotator
from caspr.experiments.settings import (
    DataSettings,
    OnData,
    RunSettings,
    TaskOnData,
    TextSettings,
    read_experiment,
)
from caspr.experiments.train import CORPORA, Read, load, prepare, train

SAMPLES = 32
LIMITS = (100, 200, 400, 800)  # characters per text. Longer texts are only used if there are too few short ones
WRITING = 20  # the first limit if a text has to be written, because then every character is an example


class NothingToAskError(Exception):
    """The task has no answer in this language, such as a translation into English of an English text."""


@dataclass(frozen=True, kw_only=True)
class Check:
    """One task on one dataset in one language, with the settings to train it. Tasks about words have no language."""

    name: str
    task: str
    settings: RunSettings


@dataclass(frozen=True, kw_only=True)
class Result:
    """What came out. The score is on the samples that were trained on."""

    name: str
    samples: int
    answers: int  # different ones
    features: int  # different ones that were declared
    score: float
    steps: int
    left: bool  # whether any comparison still gives loss

    @property
    def learned(self) -> bool:
        """Whether the samples are known by heart. With one answer, there was nothing to learn."""
        return self.samples >= SAMPLES and self.answers > 1 and not self.left

    @override
    def __str__(self) -> str:
        """Write one row of a table."""
        said = "by heart" if self.learned else "loss left" if self.left else "too few samples or answers"
        cells = (self.name, self.samples, self.answers, self.features, f"{self.score:.0f}%", self.steps, said)
        return f"| {' | '.join(map(str, cells))} |"


HEADER = """| Data, language and task | Samples | Different answers | Features | Score | Steps | Result |
|---|---|---|---|---|---|---|"""


def checks(runs: Iterable[RunSettings]) -> Iterator[Check]:
    """Take the tasks of all runs apart, in every language of their data. Those on the same data stay together."""
    for run in runs:
        on_data = {name: task for name, task in run.tasks.named.items() if isinstance(task, OnData)}
        for key, data in run.tasks.data.items():
            each = [replace(data, language=language) for language in CORPORA[data.source].languages]
            for own in [data] if data.language == "all" else each:
                described = {key: own}
                for name, task in on_data.items():
                    if task.data == key:
                        settings = replace(run, tasks=replace(run.tasks, data=described, named={name: task}))
                        yield Check(name=f"{own.source}/{own.language}/{name}", task=name, settings=settings)
        for name in run.tasks.named.keys() - on_data.keys():
            settings = replace(run, tasks=replace(run.tasks, data={}, named={name: run.tasks.named[name]}))
            yield Check(name=f"words/{name}", task=name, settings=settings)


def do(check: Check, *, read: Read = load) -> Result:
    """Learn the samples of one check. Every round has the same ones, also for a task that can vary."""
    settings, data = check.settings, None
    task = settings.tasks.named[check.task]
    if isinstance(task, OnData):
        data = _short(task, settings.tasks.data[task.data], read)
        task = _small(task, data)
        settings = replace(settings, tasks=replace(settings.tasks, named={check.task: task}))
    made = prepare(settings, read=read if data is None else lambda *_: data)[check.task]
    examples = _agreeing(made.splits["train"])
    if not isinstance(task, TextSettings):  # which writes a text in many examples, one for each character
        rng = random.Random(settings.seed)  # noqa: S311, this is not about secrets
        examples = rng.sample(examples, k=min(SAMPLES, len(examples)))
    made = replace(made, splits={"train": examples}, in_round=None)
    trained = train({check.task: made}, settings, look=lambda *_: None)
    return Result(
        name=check.name,
        samples=_texts(examples) if isinstance(task, TextSettings) else len(examples),
        answers=len({str(target.right) for example in examples for target in example.targets}),
        features=len({feature for example in examples for token in example.tokens() for feature in token.features}),
        score=trained.score(made, "train"),
        steps=trained.outcome.progress.steps,
        left=trained.outcome.progress.loss_left,
    )


def _texts(examples: Sequence[Example]) -> int:
    """Count the texts that are written. Each has one last character."""
    return sum(target.right == Ranked(answer=END) for example in examples for target in example.targets)


def _small(task: TaskOnData, data: Dataset) -> TaskOnData:
    """Use few records, and tell the model the language if it is known and not what is asked."""
    annotator = build_annotator(task)
    told = "language" in data.concepts and "language" not in annotator.needs
    known = (*task.known, "language") if told else task.known
    chain = Chain(name=task.data, data=data, annotator=annotator)
    # Many more than needed, because some may give no example. Few Chinese texts have a space that can be missing
    most = 64 * SAMPLES
    if isinstance(task, TextSettings):  # which can ask for several texts about one record
        most = ceil(
            SAMPLES / min(sum(len(one.places(record)) for one in annotator.tasks) for record in chain.records("train"))
        )
    train, dev, test = (min(most, len(chain.records(split))) for split in ("train", "dev", "test"))
    return replace(
        task, known=tuple(dict.fromkeys(known)), train_records=train, dev_records=dev or "all", test_records=test
    )


def _agreeing(examples: Sequence[Example]) -> list[Example]:
    """Leave out an example if an earlier one has another answer to the same input, because nobody can learn both."""
    first: dict[tuple[Input, PlacedToken], str] = {}
    found = []
    for example in examples:
        right = {(example.input, target.task): str(target.right) for target in example.targets}
        if all(first.setdefault(asked, answer) == answer for asked, answer in right.items()):
            found.append(example)
    return found


def _short(task: TaskOnData, described: DataSettings, read: Read) -> Dataset:
    """Read the data with a limit on the length of texts, and raise the limit until there are enough samples."""
    annotator = build_annotator(task)

    def usable(data: Dataset) -> int:
        if not annotator.needs <= data.concepts:  # none of the texts that are this short has the label
            return 0
        return len(Chain(name=described.source, data=data, annotator=annotator).records("train"))

    for longest in (WRITING, *LIMITS) if isinstance(task, TextSettings) else LIMITS:
        if described.longest is None or longest < described.longest:
            data = read(replace(described, longest=longest), annotator.needs)
            if usable(data) >= SAMPLES:
                return data
    data = read(described, annotator.needs)
    if not usable(data):
        raise NothingToAskError
    return data


def main(arguments: Sequence[str] | None = None, *, read: Read = load, show: Callable[[str], None] = print) -> int:
    """Do all checks and print a row for each. Returns how many went wrong."""
    parser = argparse.ArgumentParser(description="Checks whether every task can be learned by heart.")
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--only", nargs="*", default=[""], help="the beginnings of the names of checks to do")
    given = parser.parse_args(arguments)
    show(HEADER)
    wrong = 0
    once = lru_cache(maxsize=len(LIMITS) + 1)(read)  # tasks on the same labels follow each other
    for check in checks(read_experiment(given.experiment).runs):
        if not check.name.startswith(tuple(given.only)):
            continue
        try:
            result = do(check, read=once)
        except NothingToAskError:
            show(f"| {check.name} | | | | | | nothing to ask |")
        except ValueError as error:
            show(f"| {check.name} | | | | | | {error} |")
            wrong += 1
        else:
            show(str(result))
            wrong += not result.learned
    return wrong


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    raise SystemExit(min(main(), 1))
