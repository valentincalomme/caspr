"""Prepares the tasks of a run, and trains one model on them, as the settings say."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.data.features import Declare
from caspr.data.pairs import Dataset, Pair, pair_examples
from caspr.data.sick import NEGATIONS, read_sick
from caspr.data.sources import fetch, read_manifest
from caspr.evaluation.scores import MostCommonAnswer, Reference, WordOverlap, accuracy
from caspr.experiments.build import (
    RELATIONS,
    build_course,
    build_features,
    build_input,
    build_rules,
    build_word_pairs,
)
from caspr.experiments.saved import Start, features_of, start_model
from caspr.experiments.settings import RunSettings, SavedFeatureSettings, SentencePairSettings
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Outcome, Symbols, Training

DATA = Path("data")
METRICS = {"accuracy": accuracy}
LEARNING: Mapping[str, Symbols] = {"no": "all", "known": "new", "all": "none"}  # which symbols, by what is frozen

type Look = Callable[[int, Mapping[str, float]], None]
type Read = Callable[[SentencePairSettings], Dataset]


@dataclass(frozen=True, kw_only=True)
class TaskData:
    """The examples of one task per split, with their features, and what belongs to them."""

    splits: Mapping[str, Sequence[Example]]
    metric: Callable[[Sequence[Token], Sequence[Token]], float]
    report: str
    references: Mapping[str, float]  # scores on the test examples of what needs no neural network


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


def load(settings: SentencePairSettings) -> Dataset:
    """Read the pairs of sentences that are asked for."""
    if settings.data != "sick":
        msg = f"there is no data with the name '{settings.data}', only 'sick'"
        raise ValueError(msg)
    return read_sick(file("sick"), language=settings.language, split=settings.split)


def prepare(settings: RunSettings, *, read: Read = load) -> dict[str, TaskData]:
    """Read the data of every task, and declare what is known."""
    features = features_of(settings.features)
    declare = Declare(source=build_features(features, seed=settings.seed), levels=features.levels)
    named = settings.tasks.named
    words = {name: task for name, task in named.items() if not isinstance(task, SentencePairSettings)}
    word_pairs = build_word_pairs(words, file=file)
    tasks = {}
    for name, task in named.items():
        metric = METRICS[task.metric]
        if isinstance(task, SentencePairSettings):
            tasks[name] = _sentences(read(task), task, declare)
            continue
        # What gives the answer away is not declared
        hidden = replace(declare, hidden_roles=RELATIONS[task.relation].given_away_by)
        made = word_pairs[name]
        splits = {split: [hidden.example(one) for one in examples] for split, examples in made.splits.items()}
        tasks[name] = TaskData(splits=splits, metric=metric, report=made.report(), references={})
    return tasks


def _sentences(dataset: Dataset, settings: SentencePairSettings, declare: Declare) -> TaskData:
    build = build_input(settings)
    return TaskData(
        splits={
            split: [declare.example(example) for example in pair_examples(dataset.split(split), build=build)]
            for split in ("train", "dev", "test")
        },
        metric=METRICS[settings.metric],
        report=dataset.report(),
        references=_references(dataset, settings),
    )


def _references(dataset: Dataset, settings: SentencePairSettings) -> dict[str, float]:
    known, test = dataset.split("train"), dataset.split("test")
    answers = [pair.answer for pair in known]
    learned: dict[str, Reference] = {
        "most common answer": MostCommonAnswer.learn(answers),
        "word overlap": WordOverlap.learn(_texts(known), answers, negations=NEGATIONS[settings.language]),
    }
    right = [pair.answer for pair in test]
    metric = METRICS[settings.metric]
    return {name: metric(reference.answer(_texts(test)), right) for name, reference in learned.items()}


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


def _texts(pairs: Sequence[Pair]) -> list[tuple[str, str]]:
    return [(pair.premise, pair.hypothesis) for pair in pairs]
