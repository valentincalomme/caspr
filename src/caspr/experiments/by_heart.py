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
from pathlib import Path

from caspr.data.chains import Chain
from caspr.data.records import Dataset, Language
from caspr.evaluation.scores import MostCommonAnswer, accuracy
from caspr.experiments.build import build_annotator
from caspr.experiments.settings import DataSettings, OnData, RunSettings, TaskOnData, TaskSettings, read_experiment
from caspr.experiments.train import CORPORA, Read, load, prepare, train

SAMPLES = 32
LIMITS = (300, 600)  # characters per text. Longer texts are only used if there are too few short ones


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
    features: int  # different ones that were declared
    score: float
    reference: float | None  # what always giving the most common answer scores, if the task has such an answer
    steps: int
    left: bool  # whether any comparison still gives loss

    def __str__(self) -> str:
        """Write one row of a table."""
        usual = "" if self.reference is None else f"{self.reference:.0f}%"
        cells = (self.name, self.samples, self.features, usual, f"{self.score:.0f}%", self.steps)
        return f"| {' | '.join(map(str, cells))} | {'loss left' if self.left else 'by heart'} |"


HEADER = """| Data, language and task | Samples | Features | Most common answer | Score | Steps | Result |
|---|---|---|---|---|---|---|"""


def checks(runs: Iterable[RunSettings]) -> Iterator[Check]:
    """Take the tasks of all runs apart, in every language that their data has."""
    for run in runs:
        for name, task in run.tasks.named.items():
            if not isinstance(task, OnData):
                yield Check(
                    name=f"words/{name}", task=name, settings=_with(run, replace(run.tasks, named={name: task}))
                )
                continue
            data = run.tasks.data[task.data]
            for language in CORPORA[data.source].languages:
                yield Check(
                    name=f"{data.source}/{language}/{name}",
                    task=name,
                    settings=_with(run, _alone(run.tasks, name, task, language)),
                )


def _with(run: RunSettings, tasks: TaskSettings) -> RunSettings:
    return replace(run, tasks=tasks)


def _alone(tasks: TaskSettings, name: str, task: TaskOnData, language: Language) -> TaskSettings:
    """Keep one task in one language, and tell the model which language it is."""
    data = replace(tasks.data[task.data], language=language)
    known = tuple(dict.fromkeys((*task.known, "language")))
    return replace(tasks, data={task.data: data}, named={name: replace(task, known=known)})


def do(check: Check, *, read: Read = load) -> Result:
    """Learn the samples of one check. Every round has the same ones, also for a task that can vary."""
    settings, data = check.settings, None
    task = settings.tasks.named[check.task]
    if isinstance(task, OnData):
        data = _short(task, settings.tasks.data[task.data], read)
        chain = Chain(name=check.task, data=data, annotator=build_annotator(task))
        # More records than needed, because some may turn out to give no example
        counts = {f"{split}_records": min(8 * SAMPLES, len(chain.records(split))) for split in task.records()}
        settings = _with(settings, replace(settings.tasks, named={check.task: replace(task, **counts)}))
    made = prepare(settings, read=read if data is None else lambda *_: data)[check.task]
    examples = made.splits["train"]
    if len(examples) > SAMPLES:
        examples = random.Random(settings.seed).sample(examples, SAMPLES)  # noqa: S311, this is not about secrets
    made = replace(made, splits={"train": examples}, in_round=None)
    trained = train({check.task: made}, settings, look=lambda *_: None)
    answers = [answer for example in examples for answer in example.answers()]
    usual = MostCommonAnswer.learn(answers).token if answers else None
    return Result(
        name=check.name,
        samples=len(examples),
        features=len({feature for example in examples for token in example.tokens() for feature in token.features}),
        score=trained.score(made, "train"),
        reference=None if usual is None else accuracy([usual] * len(answers), answers),
        steps=trained.outcome.progress.steps,
        left=trained.outcome.progress.loss_left,
    )


def _short(task: TaskOnData, described: DataSettings, read: Read) -> Dataset:
    """Read the data with a limit on the length of texts, and raise the limit until there are enough samples."""
    annotator = build_annotator(task)
    limits = [limit for limit in LIMITS if described.longest is None or limit < described.longest]
    for limit in limits:
        data = read(replace(described, longest=limit), annotator.needs)
        if len(Chain(name=described.source, data=data, annotator=annotator).records("train")) >= SAMPLES:
            return data
    return read(described, annotator.needs)


def main(arguments: Sequence[str] | None = None, *, read: Read = load, show: Callable[[str], None] = print) -> int:
    """Do all checks and print a row for each. Returns how many samples could not be made or were not learned."""
    parser = argparse.ArgumentParser(description="Checks whether every task can be learned by heart.")
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--only", nargs="*", default=[""], help="the beginnings of the names of checks to do")
    given = parser.parse_args(arguments)
    show(HEADER)
    problems = 0
    for check in checks(read_experiment(given.experiment).runs):
        if not check.name.startswith(tuple(given.only)):
            continue
        try:
            result = do(check, read=read)
        except ValueError as error:
            show(f"| {check.name} | | | | | | {error} |")
            problems += 1
        else:
            show(str(result))
            problems += result.left
    return problems


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    raise SystemExit(min(main(), 1))
