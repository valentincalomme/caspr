"""Keeping a trained model for later. Shown in tutorial/saving.md."""

from pathlib import Path

# --8<-- [start:imports]
from caspr.core.vocabulary import Vocabulary
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.build import build_model
from caspr.experiments.saved import load_model, save_model
from caspr.experiments.settings import GatedSettings, ModelSettings
from caspr.model.predictor import Predictor

# --8<-- [end:imports]


def test_save_and_load_a_model(tmp_path: Path) -> None:
    """The loaded model gives the same prediction."""
    folder = tmp_path
    # --8<-- [start:build]
    examples = ten_pairs(build=SegmentInput())
    vocabulary = Vocabulary.of(token for example in examples for token in example.request.tokens())
    settings = ModelSettings(
        size=64, layers=2, reader_layers=1, heads=4, dropout=0.0, merge=GatedSettings(kind="gated", levels=1)
    )
    predictor = Predictor(model=build_model(settings, vocabulary, seed=0), vocabulary=vocabulary)
    # --8<-- [end:build]
    # --8<-- [start:save]
    save_model(folder / "small.pt", predictor, settings)
    loaded = load_model(folder / "small.pt")

    request = examples[0].request
    assert loaded.predict(request) == predictor.predict(request)

    entailment = request.candidates[0]
    assert loaded.embedder(entailment).equal(predictor.embedder(entailment))
    # --8<-- [end:save]
