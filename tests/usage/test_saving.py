"""Keeping a trained model for later. Shown in tutorial/saving.md."""

from dataclasses import replace
from pathlib import Path

# --8<-- [start:imports]
from caspr.core.requests import Example, Input, PlacedToken
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.build import build_model
from caspr.experiments.saved import load_model, save_model
from caspr.experiments.settings import (
    AttentionSettings,
    FeatureSettings,
    GatedSettings,
    ModelSettings,
    TransformerSettings,
)
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training

# --8<-- [end:imports]


def test_save_and_load_a_model(tmp_path: Path) -> None:
    """The loaded model gives the same prediction."""
    folder = tmp_path
    # --8<-- [start:build]
    examples = ten_pairs(build=SegmentInput())
    vocabulary = Vocabulary.of(token for example in examples for token in example.tokens())
    features = FeatureSettings(size=32, levels=1, merge=GatedSettings(kind="gated"), files={})
    settings = ModelSettings(
        size=64,
        dropout=0.0,
        projection="tanh",
        segments="numbered",
        encoder=TransformerSettings(kind="transformer", layers=2, heads=4),
        reader=AttentionSettings(kind="attention", layers=1, heads=4),
    )
    predictor = Predictor(model=build_model(features, settings, vocabulary, seed=0), vocabulary=vocabulary)
    # --8<-- [end:build]
    # --8<-- [start:save]
    save_model(folder / "small.pt", predictor, features, settings)
    loaded = load_model(folder / "small.pt")

    [request] = examples[0].requests()
    assert loaded.predict(request) == predictor.predict(request)

    entailment = request.candidates[0]
    assert loaded.embedder(entailment).equal(predictor.embedder(entailment))
    # --8<-- [end:save]
    # --8<-- [start:something-new]
    spanish = Token(language="spanish")
    whole_text = PlacedToken(token=spanish, start=0, end=request.input.length)
    in_spanish = replace(request, input=Input(tokens=(*request.input.tokens, whole_text)))
    vocabulary = loaded.vocabulary
    assert not vocabulary.knows(spanish)

    Training(
        model=loaded.model,
        examples=[Example.single(request=in_spanish, answer=entailment)],
        vocabulary=vocabulary,
        objective=RankingHinge(),
        course=RoundsByLength([in_spanish.input.length], batch_size=1, seed=0),
        rules=[],
        settings=FitSettings(rounds=1, seed=0, learning_rate=1e-3, weight_decay=0.05),
    ).run()

    assert vocabulary.knows(spanish)
    # --8<-- [end:something-new]
