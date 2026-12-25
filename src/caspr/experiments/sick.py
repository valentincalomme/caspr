"""Trains on SICK, and puts the result next to the references. Takes over from the pilot.

  uv run python -m caspr.experiments.sick                     about 1M parameters, English, 40 rounds
  uv run python -m caspr.experiments.sick --language nl       Dutch, the same pairs
  uv run python -m caspr.experiments.sick --hide-premise      control: should not beat the most common answer by much

Settings from a file, and a record of every run, come with milestone 3 of docs/plan.md.
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.core.vocabulary import UNKNOWN, Vocabulary
from caspr.data.pairs import Dataset, Language, Pair, pair_examples
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import InputBuilder, LastSegmentInput, SegmentInput
from caspr.data.sick import NEGATIONS, read_sick
from caspr.data.sources import fetch, read_manifest
from caspr.evaluation.scores import MostCommonAnswer, Reference, WordOverlap, accuracy
from caspr.model.caspr import CasprModel
from caspr.model.encoder import TransformerEncoder
from caspr.model.identity import IdentityMerge
from caspr.model.predictor import Predictor
from caspr.model.reader import AttentionReader
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Outcome, fit
from caspr.training.stopping import NothingLeftToLearn, StopRule

DATA = Path("data")


@dataclass(frozen=True, kw_only=True)
class Settings:
    """Everything that can differ between two runs. The numbers are those of the pilot, and not tuned."""

    language: Language = "en"
    hide_premise: bool = False
    rounds: int = 40
    seed: int = 0
    size: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = 0.2
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.05
    margin: float = 0.2
    look_every: int = 5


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
    """Score what needs no neural network."""
    known, test = dataset.split("train"), dataset.split("test")
    answers = [pair.answer for pair in known]
    learned: dict[str, Reference] = {
        "most common answer": MostCommonAnswer.learn(answers),
        "word overlap": WordOverlap.learn(_texts(known), answers, negations=NEGATIONS[language]),
    }
    right = [pair.answer for pair in test]
    return {name: accuracy(reference.answer(_texts(test)), right) for name, reference in learned.items()}


def build_model(vocabulary: Vocabulary, settings: Settings) -> CasprModel:
    """Build a model with random weights."""
    torch.manual_seed(settings.seed)
    size, heads, dropout = settings.size, settings.heads, settings.dropout
    return CasprModel(
        merge=IdentityMerge(symbols=len(vocabulary), size=size),
        encoder=TransformerEncoder(size=size, layers=settings.layers, heads=heads, dropout=dropout),
        reader=AttentionReader(size=size, layers=2, heads=heads, dropout=dropout),
    )


def train(
    dataset: Dataset, settings: Settings, *, rules: Sequence[StopRule], show: Callable[[str], None] = print
) -> Trained:
    """Train on the training pairs, and look at the development pairs along the way. Never touches the test pairs."""
    build = LastSegmentInput() if settings.hide_premise else SegmentInput()
    examples, dev = (pair_examples(dataset.split(name), build=build) for name in ("train", "dev"))
    unknown = Token(key="character", value=UNKNOWN)
    vocabulary = Vocabulary.of([unknown, *(token for example in examples for token in example.request.tokens())])
    model = build_model(vocabulary, settings)
    predictor = Predictor(model=model, vocabulary=vocabulary)

    def look(number: int) -> None:
        if number % settings.look_every == 0:
            learned, new = _score(predictor, examples[:1000]), _score(predictor, dev)
            show(f"round {number}: {learned:.1f} on the first 1,000 training pairs, {new:.1f} on development")

    outcome = fit(
        model,
        examples,
        vocabulary,
        objective=RankingHinge(margin=settings.margin),
        rounds=RoundsByLength(
            [example.request.input.length for example in examples], batch_size=settings.batch_size, seed=settings.seed
        ),
        rules=rules,
        settings=FitSettings(
            rounds=settings.rounds,
            seed=settings.seed,
            learning_rate=settings.learning_rate,
            weight_decay=settings.weight_decay,
        ),
        on_round=look,
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return Trained(predictor=predictor, build=build, parameters=parameters, outcome=outcome)


def _score(predictor: Predictor, examples: Sequence[Example]) -> float:
    given = predictor.predict_all([example.request for example in examples])
    return accuracy([prediction.answer for prediction in given], [example.answer for example in examples])


def _texts(pairs: Sequence[Pair]) -> list[tuple[str, str]]:
    return [(pair.premise, pair.hypothesis) for pair in pairs]


def main(arguments: Sequence[str] | None = None) -> None:
    """Run once, and print the result next to the references."""
    parser = argparse.ArgumentParser(description="Train on SICK, and compare with the references.")
    parser.add_argument("--language", choices=("en", "nl"), default="en")
    parser.add_argument("--hide-premise", action="store_true")
    parser.add_argument("--rounds", type=int, default=Settings.rounds)
    parser.add_argument("--seed", type=int, default=Settings.seed)
    parser.add_argument("--size", type=int, default=Settings.size)
    parser.add_argument("--layers", type=int, default=Settings.layers)
    settings = Settings(**vars(parser.parse_args(arguments)))
    dataset = load(settings.language)
    print(dataset.report())
    trained = train(dataset, settings, rules=[NothingLeftToLearn()])
    done = trained.outcome.progress
    print(f"stopped for: {trained.outcome.reason}, after {done.steps} steps and {done.hours * 60:.1f} minutes")
    for name, score in references(dataset, language=settings.language).items():
        print(f"{name}: {score:.1f} on test")
    print(f"model with {trained.parameters / 1e6:.1f}M parameters: {trained.score(dataset.split('test')):.1f} on test")


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    main()
