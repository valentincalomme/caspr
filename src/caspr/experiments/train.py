"""Trains one model on SICK, as the settings say."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.core.vocabulary import UNKNOWN, Vocabulary
from caspr.data.features import Declare
from caspr.data.pairs import Dataset, Language, Pair, pair_examples
from caspr.data.sick import NEGATIONS, read_sick
from caspr.data.sources import fetch, read_manifest
from caspr.data.word_pairs import PairExamples
from caspr.evaluation.scores import MostCommonAnswer, Reference, WordOverlap, accuracy
from caspr.experiments.build import (
    RELATIONS,
    build_course,
    build_features,
    build_input,
    build_model,
    build_rules,
    build_word_pairs,
)
from caspr.experiments.settings import GatedSettings, RunSettings
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Outcome, Training

DATA = Path("data")

type Look = Callable[[int, float, float], None]


@dataclass(frozen=True, kw_only=True)
class Trained:
    """A model with the weights at the end of training, and how training went."""

    predictor: Predictor
    examples: Callable[[Sequence[Pair]], Sequence[Example]]
    parameters: int
    outcome: Outcome
    word_pairs: Mapping[str, PairExamples]

    def score(self, pairs: Sequence[Pair]) -> float:
        """Return the percentage of these pairs that is answered right."""
        return _score(self.predictor, self.examples(pairs))

    def score_word_pairs(self) -> dict[str, float]:
        """Return the percentage per task about words, on its test examples."""
        return {f"test {name}": _score(self.predictor, made.splits["test"]) for name, made in self.word_pairs.items()}


def file(name: str) -> Path:
    """Return the path of a source in the manifest, after downloading it if needed."""
    return fetch(read_manifest(DATA / "manifest.toml")[name], DATA / "raw")


def load(language: Language) -> Dataset:
    """Read SICK."""
    return read_sick(file("sick"), language=language)


def references(dataset: Dataset, *, language: Language) -> dict[str, float]:
    """Score on the test pairs what needs no neural network."""
    known, test = dataset.split("train"), dataset.split("test")
    answers = [pair.answer for pair in known]
    learned: dict[str, Reference] = {
        "most common answer": MostCommonAnswer.learn(answers),
        "word overlap": WordOverlap.learn(_texts(known), answers, negations=NEGATIONS[language]),
    }
    right = [pair.answer for pair in test]
    return {name: accuracy(reference.answer(_texts(test)), right) for name, reference in learned.items()}


def train(dataset: Dataset, settings: RunSettings, *, look: Look, checkpoint: Path | None = None) -> Trained:
    """Train on the training pairs. Never touches the test pairs.

    `look` gets the number of the round, and the scores on the first 1,000 training pairs and on development.
    """
    build = build_input(settings.data)
    training = settings.training
    source = build_features(settings.data.features, seed=settings.seed)
    levels = settings.model.merge.levels if isinstance(settings.model.merge, GatedSettings) else 0
    declare = Declare(source=source, levels=levels)

    def examples_of(some: Sequence[Pair]) -> list[Example]:
        return [declare.example(example) for example in pair_examples(some, build=build)]

    pairs, dev = (examples_of(dataset.split(name)) for name in ("train", "dev"))
    word_pairs = {
        name: _declared(made, replace(declare, hidden_roles=RELATIONS[name].given_away_by))
        for name, made in build_word_pairs(settings.data.word_pairs, build=build, file=file).items()
    }
    tasks = {"entailment": pairs, **{name: made.splits["train"] for name, made in word_pairs.items()}}
    examples = [example for own in tasks.values() for example in own]
    unknown = Token(key="character", value=UNKNOWN)
    known = source.tokens() if source else ()
    used = (token for example in examples for token in example.request.tokens())
    vocabulary = Vocabulary.of([unknown, *known, *used])
    model = build_model(settings.model, vocabulary, seed=settings.seed)
    predictor = Predictor(model=model, vocabulary=vocabulary)

    def on_round(number: int) -> None:
        if number % training.look_every == 0:
            look(number, _score(predictor, pairs[:1000]), _score(predictor, dev))

    outcome = Training(
        model=model,
        examples=examples,
        vocabulary=vocabulary,
        objective=RankingHinge(margin=training.margin),
        course=build_course(settings.sampler, tasks, batch_size=training.batch_size, seed=settings.seed),
        rules=build_rules(settings.stop),
        settings=FitSettings(
            rounds=training.rounds,
            seed=settings.seed,
            learning_rate=training.learning_rate,
            weight_decay=training.weight_decay,
        ),
    ).run(on_round=on_round, checkpoint=checkpoint)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return Trained(
        predictor=predictor,
        examples=examples_of,
        parameters=parameters,
        outcome=outcome,
        word_pairs=word_pairs,
    )


def _declared(made: PairExamples, declare: Declare) -> PairExamples:
    """Declare features on the examples of every split, but not those that give the answer away."""
    return replace(
        made, splits={name: tuple(declare.example(example) for example in own) for name, own in made.splits.items()}
    )


def _score(predictor: Predictor, examples: Sequence[Example]) -> float:
    given = predictor.predict_all([example.request for example in examples])
    return accuracy([prediction.answer for prediction in given], [example.answer for example in examples])


def _texts(pairs: Sequence[Pair]) -> list[tuple[str, str]]:
    return [(pair.premise, pair.hypothesis) for pair in pairs]
