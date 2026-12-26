"""Prepares the tasks of a run, and trains one model on them, as the settings say."""

from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import accumulate
from pathlib import Path

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.data.features import Declare
from caspr.data.items import Dataset, Item, take
from caspr.data.sick import read_sick
from caspr.data.sources import fetch, read_manifest
from caspr.data.tasks import RenewedExamples, make_examples
from caspr.evaluation.scores import NEGATIONS, MostCommonAnswer, WordOverlap, accuracy
from caspr.experiments.build import (
    RELATIONS,
    build_course,
    build_features,
    build_rules,
    build_task,
    build_word_pairs,
)
from caspr.experiments.saved import Start, features_of, start_model
from caspr.experiments.settings import (
    DataSettings,
    FewWordSettings,
    LabelSettings,
    MetricName,
    OnData,
    RealWordSettings,
    RunSettings,
    SavedFeatureSettings,
    TaskOnData,
)
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Outcome, Symbols, Training

DATA = Path("data")
METRICS = {"accuracy": accuracy}
LEARNING: Mapping[str, Symbols] = {"no": "all", "known": "new", "all": "none"}  # which symbols, by what is frozen

type InRound = Callable[[int], Callable[[int], Example]]  # from a round to what gives the example at a position
type Look = Callable[[int, Mapping[str, float]], None]
type Read = Callable[[DataSettings], Dataset]


@dataclass(frozen=True, kw_only=True)
class TaskData:
    """The examples of one task per split, with their features, and what belongs to them."""

    splits: Mapping[str, Sequence[Example]]
    metric: Callable[[Sequence[Token], Sequence[Token]], float]
    report: str
    references: Mapping[str, float]  # scores on the test examples of what needs no neural network
    in_round: InRound | None = None  # for a task that varies: other training examples in every round


@dataclass(frozen=True, kw_only=True)
class Trained:
    """A model with the weights at the end of training, and how training went."""

    start: Start
    parameters: int
    outcome: Outcome

    @property
    def predictor(self) -> Predictor:
        """The model and its vocabulary, which training changed."""
        return self.start.predictor

    def score(self, task: TaskData, split: str) -> float:
        """Score the answers on one split, with the metric of the task."""
        return _score(self.predictor, task, task.splits[split])


def file(name: str) -> Path:
    """Return the path of a source in the manifest, after downloading it if needed."""
    return fetch(read_manifest(DATA / "manifest.toml")[name], DATA / "raw")


def load(settings: DataSettings) -> Dataset:
    """Read the items from the source that is asked for."""
    if settings.source not in SOURCES:
        msg = f"there is no source '{settings.source}', only {', '.join(SOURCES)}"
        raise ValueError(msg)
    return SOURCES[settings.source](settings)


# A new source is one more line here
SOURCES: Mapping[str, Read] = {
    "sick": lambda settings: read_sick(file("sick"), language=settings.language, split=settings.split),
}


def prepare(settings: RunSettings, *, read: Read = load) -> dict[str, TaskData]:
    """Read the data, make the examples of every task, and declare what is known."""
    features = features_of(settings.features)
    declare = Declare(source=build_features(features, seed=settings.seed), levels=features.levels)
    named, described = settings.tasks.named, settings.tasks.data
    word_pairs = build_word_pairs(
        {name: task for name, task in named.items() if isinstance(task, FewWordSettings | RealWordSettings)}, file=file
    )
    used = {task.data for task in named.values() if isinstance(task, OnData)}
    data = {name: read(one) for name, one in described.items() if name in used}  # once, whatever number of tasks
    tasks = {}
    for name, task in named.items():
        if isinstance(task, FewWordSettings | RealWordSettings):
            # What gives the answer away is not declared
            hidden = replace(declare, hidden_roles=RELATIONS[task.relation].given_away_by)
            made = word_pairs[name]
            tasks[name] = _task_data(made.splits, task.metric, made.report(), hidden)
        else:
            tasks[name] = _on_data(
                name, task, data[task.data], described=described[task.data], declare=declare, seed=settings.seed
            )
    return tasks


def _on_data(  # noqa: PLR0913, only called by the function above
    name: str, task: TaskOnData, data: Dataset, *, described: DataSettings, declare: Declare, seed: int
) -> TaskData:
    """Make the examples of one task. Which items it may train on follows from the data only."""
    maker, plan = build_task(task, data), described.split
    used: dict[str, Sequence[Item]] = {}
    for split, count in task.items().items():
        items = [item for item in data.splits[split] if not isinstance(task, LabelSettings) or item.about(task.field)]
        if count != "all" and count > len(items):
            msg = f"the task '{name}' asks for {count} items in {split}, and there are only {len(items)}"
            raise ValueError(msg)
        used[split] = items if count == "all" else take(items, count, plan=plan)
    # What is scored is the same for every seed of the run. What is trained on differs, as the start of the model does
    seeds = {split: f"{seed if split == 'train' else plan.seed}, {name}, {split}" for split in used}
    splits = {split: make_examples(maker, items, seed=seeds[split]) for split, items in used.items()}
    for split in ("train", "test"):
        if not splits[split]:
            msg = f"the task '{name}' has no examples in {split}"
            raise ValueError(msg)
    made = _task_data(splits, task.metric, data.report(), declare)
    if maker.varies:
        renewed = RenewedExamples(maker, used["train"], seed=seeds["train"])
        made = replace(made, in_round=lambda number: _declared(renewed.in_round(number), declare))
    if isinstance(task, LabelSettings) and "word overlap" in task.references:
        known, test = ([_labeled(item, task.field) for item in used[split]] for split in ("train", "test"))
        overlap = WordOverlap.learn(
            [texts for texts, _ in known],
            [answer for _, answer in known],
            negations=NEGATIONS[described.language],
        )
        score = made.metric(overlap.answer([texts for texts, _ in test]), [answer for _, answer in test])
        made = replace(made, references={**made.references, "word overlap": score})
    return made


def _task_data(splits: Mapping[str, Sequence[Example]], metric: MetricName, report: str, declare: Declare) -> TaskData:
    """Declare what is known, and score always giving the most common answer."""
    counts = ", ".join(f"{split} {len(examples)}" for split, examples in splits.items())
    known, test = (
        [example.answer for example in splits.get("train", ())],
        [example.answer for example in splits.get("test", ())],
    )
    references = (
        {"most common answer": METRICS[metric]([MostCommonAnswer.learn(known).token] * len(test), test)}
        if known and test
        else {}
    )
    return TaskData(
        splits={split: [declare.example(example) for example in examples] for split, examples in splits.items()},
        metric=METRICS[metric],
        report=f"examples: {counts}\n{report}",
        references=references,
    )


def _declared(example: Callable[[int], Example], declare: Declare) -> Callable[[int], Example]:
    return cache(lambda position: declare.example(example(position)))  # asked for more than once in a step


def _joined(tasks: Mapping[str, TaskData]) -> InRound | None:
    """Put the examples of all tasks in one list, those that vary and those that don't."""
    if all(task.in_round is None for task in tasks.values()):
        return None
    lists = [(task.splits.get("train", ()), task.in_round) for task in tasks.values()]
    starts = list(accumulate((len(own) for own, _ in lists), initial=0))

    def in_round(number: int) -> Callable[[int], Example]:
        ways = [own.__getitem__ if renewed is None else renewed(number) for own, renewed in lists]

        def example(position: int) -> Example:
            task = bisect_right(starts, position) - 1
            return ways[task](position - starts[task])

        return example

    return in_round


def _labeled(item: Item, field: str) -> tuple[tuple[str, str], Token]:
    first, second = item.segments
    (label,) = item.about(field)
    return (first.text, second.text), label.value


def train(
    tasks: Mapping[str, TaskData], settings: RunSettings, *, look: Look, checkpoint: Path | None = None
) -> Trained:
    """Train on the training examples of all tasks. Never touches the test examples.

    `look` gets the number of the round, and per task the scores on the first 1,000 training examples and on
    development.
    """
    training = settings.training
    examples = {name: task.splits.get("train", ()) for name, task in tasks.items()}
    start = start_model(settings)
    predictor = start.predictor

    def on_round(number: int) -> None:
        if number % training.metrics.every == 0:
            scores: dict[str, float] = {}
            for name, task in tasks.items():
                seen = {"training": examples[name][:1000], "development": task.splits.get("dev", ())}
                scores |= {f"{name}/{kind}": _score(predictor, task, some) for kind, some in seen.items() if some}
            look(number, scores)

    outcome = Training(
        model=predictor.model,
        examples=[example for own in examples.values() for example in own],
        in_round=_joined(tasks),
        vocabulary=predictor.vocabulary,
        objective=RankingHinge(margin=training.margin),
        course=build_course(settings.tasks.sampler, examples, batch_size=training.batch_size, seed=settings.seed),
        rules=build_rules(training.stop),
        settings=FitSettings(
            rounds=training.rounds,
            seed=settings.seed,
            learning_rate=training.learning_rate,
            weight_decay=training.weight_decay,
            symbols=LEARNING[settings.features.frozen]
            if isinstance(settings.features, SavedFeatureSettings)
            else "all",
        ),
    ).run(on_round=on_round, checkpoint=checkpoint, save_every=training.checkpoints.every)
    parameters = sum(parameter.numel() for parameter in predictor.model.parameters())
    return Trained(start=start, parameters=parameters, outcome=outcome)


def _score(predictor: Predictor, task: TaskData, examples: Sequence[Example]) -> float:
    given = predictor.predict_all([example.request for example in examples])
    return task.metric([prediction.answer for prediction in given], [example.answer for example in examples])
