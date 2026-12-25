"""Trains one model on SICK, as the settings say."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.core.vocabulary import UNKNOWN, Vocabulary
from caspr.data.pairs import Dataset, Language, Pair, pair_examples
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import InputBuilder
from caspr.data.sick import NEGATIONS, read_sick
from caspr.data.sources import fetch, read_manifest
from caspr.evaluation.scores import MostCommonAnswer, Reference, WordOverlap, accuracy
from caspr.experiments.build import build_input, build_model, build_rules
from caspr.experiments.settings import RunSettings
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Outcome, fit

DATA = Path("data")

type Look = Callable[[int, float, float], None]


@dataclass(frozen=True, kw_only=True)
class Trained:
    """A model with the weights at the end of training, and how training went."""

    predictor: Predictor
    build: InputBuilder
    parameters: int
    outcome: Outcome

    def score(self, pairs: Sequence[Pair]) -> float:
        """Return the percentage of these pairs that is answered right."""
        return _score(self.predictor, pair_examples(pairs, build=self.build))


def load(language: Language) -> Dataset:
    """Read SICK, after downloading it if needed."""
    return read_sick(fetch(read_manifest(DATA / "manifest.toml")["sick"], DATA / "raw"), language=language)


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
    examples, dev = (pair_examples(dataset.split(name), build=build) for name in ("train", "dev"))
    unknown = Token(key="character", value=UNKNOWN)
    vocabulary = Vocabulary.of([unknown, *(token for example in examples for token in example.request.tokens())])
    model = build_model(settings.model, vocabulary, seed=settings.seed)
    predictor = Predictor(model=model, vocabulary=vocabulary)

    def on_round(number: int) -> None:
        if number % training.look_every == 0:
            look(number, _score(predictor, examples[:1000]), _score(predictor, dev))

    lengths = [example.request.input.length for example in examples]
    outcome = fit(
        model,
        examples,
        vocabulary,
        objective=RankingHinge(margin=training.margin),
        rounds=RoundsByLength(lengths, batch_size=training.batch_size, seed=settings.seed),
        rules=build_rules(settings.stop),
        settings=FitSettings(
            rounds=training.rounds,
            seed=settings.seed,
            learning_rate=training.learning_rate,
            weight_decay=training.weight_decay,
        ),
        on_round=on_round,
        checkpoint=checkpoint,
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return Trained(predictor=predictor, build=build, parameters=parameters, outcome=outcome)


def _score(predictor: Predictor, examples: Sequence[Example]) -> float:
    given = predictor.predict_all([example.request for example in examples])
    return accuracy([prediction.answer for prediction in given], [example.answer for example in examples])


def _texts(pairs: Sequence[Pair]) -> list[tuple[str, str]]:
    return [(pair.premise, pair.hypothesis) for pair in pairs]
