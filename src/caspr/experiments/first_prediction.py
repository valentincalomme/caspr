"""Learns ten made-up sentence pairs by heart, and predicts them.

It shows that the parts work together, and says nothing about language. Not an experiment of the thesis.

  uv run python -m caspr.experiments.first_prediction
"""

from collections.abc import Sequence

from caspr.core.requests import Example
from caspr.core.vocabulary import Vocabulary
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import PAIRS, ten_pairs
from caspr.experiments.build import build_model
from caspr.experiments.settings import (
    AttentionSettings,
    FeatureSettings,
    GatedSettings,
    ModelSettings,
    TransformerSettings,
)
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, InRound, Outcome, Training
from caspr.training.stopping import NothingLeftToLearn

FEATURES = FeatureSettings(size=64, levels=2, merge=GatedSettings(kind="gated"), files={})
MODEL = ModelSettings(
    size=64,
    dropout=0.0,
    projection="tanh",
    segments="numbered",
    encoder=TransformerSettings(kind="transformer", layers=2, heads=4),
    reader=AttentionSettings(kind="attention", layers=1, heads=4),
)


def learn_by_heart(
    examples: Sequence[Example], *, seed: int, rounds: int, in_round: InRound | None = None
) -> tuple[Predictor, Outcome]:
    """Train a model that is just large enough for ten examples, until none gives any loss.

    With `in_round`, they are other ones in every round. Then only the number of rounds ends it.
    """
    vocabulary = Vocabulary()  # training adds what it meets
    model = build_model(FEATURES, MODEL, vocabulary, seed=seed)
    outcome = Training(
        model=model,
        examples=examples,
        vocabulary=vocabulary,
        objective=RankingHinge(),
        course=RoundsByLength([example.input.length for example in examples], batch_size=4, seed=seed),
        rules=[NothingLeftToLearn()],
        settings=FitSettings(rounds=rounds, seed=seed, learning_rate=1e-3, weight_decay=0.05),
        in_round=in_round,
    ).run()
    return Predictor(model=model, vocabulary=vocabulary), outcome


def main() -> None:
    """Learn the ten pairs, and print what the model answers."""
    examples = ten_pairs(build=SegmentInput())
    predictor, outcome = learn_by_heart(examples, seed=0, rounds=300)
    print(f"stopped after {outcome.progress.steps} steps, for: {outcome.reason}")
    for (premise, hypothesis, answer), example in zip(PAIRS, examples, strict=True):
        prediction = predictor.predict(example.requests()[0])
        distances = ", ".join(f"{token.value} {distance:.2f}" for token, distance in prediction.distances.items())
        print(f"{premise} / {hypothesis}: {prediction.answer.value} (should be {answer.value}) | {distances}")


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    main()
