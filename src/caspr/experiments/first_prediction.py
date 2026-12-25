"""Learns ten made-up sentence pairs by heart, and predicts them.

It shows that the parts work together, and says nothing about language. Not an experiment of the thesis.

  uv run python -m caspr.experiments.first_prediction
"""

from collections.abc import Sequence

import torch

from caspr.core.requests import Example
from caspr.core.vocabulary import Vocabulary
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import PAIRS, ten_pairs
from caspr.model.batch import make_batch
from caspr.model.caspr import CasprModel
from caspr.model.encoder import TransformerEncoder
from caspr.model.identity import IdentityMerge
from caspr.model.predictor import Predictor
from caspr.model.reader import AttentionReader
from caspr.objective.hinge import Objective, RankingHinge


def small_model(vocabulary: Vocabulary, *, seed: int) -> CasprModel:
    """Build a model that is just large enough for ten examples."""
    torch.manual_seed(seed)
    return CasprModel(
        merge=IdentityMerge(symbols=len(vocabulary), size=64),
        encoder=TransformerEncoder(size=64, layers=2, heads=4, dropout=0.0),
        reader=AttentionReader(size=64, layers=1, heads=4, dropout=0.0),
    )


def learn_by_heart(
    model: CasprModel, examples: Sequence[Example], vocabulary: Vocabulary, *, objective: Objective, max_steps: int
) -> int | None:
    """Train on all examples at once. Return the steps until none gave any loss, or None if that didn't happen."""
    batch = make_batch([example.request for example in examples], vocabulary)
    answers = torch.tensor([batch.candidate_tokens.index(example.answer) for example in examples])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(max_steps):
        loss = objective(model(batch), answers)
        if not loss.any():
            return step
        optimizer.zero_grad()
        loss.mean().backward()
        optimizer.step()
    return None


def main() -> None:
    """Learn the ten pairs, and print what the model answers."""
    examples = ten_pairs(build=SegmentInput())
    vocabulary = Vocabulary.of(token for example in examples for token in example.request.tokens())
    model = small_model(vocabulary, seed=0)
    steps = learn_by_heart(model, examples, vocabulary, objective=RankingHinge(margin=0.2), max_steps=1000)
    print("some examples still give loss" if steps is None else f"no example gives any loss after {steps} steps")
    predictor = Predictor(model=model, vocabulary=vocabulary)
    for (premise, hypothesis, answer), example in zip(PAIRS, examples, strict=True):
        prediction = predictor.predict(example.request)
        distances = ", ".join(f"{token.value} {distance:.2f}" for token, distance in prediction.distances.items())
        print(f"{premise} / {hypothesis}: {prediction.answer.value} (should be {answer.value}) | {distances}")


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    main()
