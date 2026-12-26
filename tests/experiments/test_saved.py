"""Tests of saving and loading a trained model."""

from pathlib import Path

import pytest
import torch

from caspr.core.vocabulary import Vocabulary
from caspr.data.features import Declare
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.build import build_model
from caspr.experiments.saved import load_model, save_model
from caspr.experiments.settings import GatedSettings, IdentitySettings, ModelSettings
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training

EXAMPLES = ten_pairs(build=SegmentInput())
WITH_FEATURES = [Declare(levels=2).example(example) for example in EXAMPLES]
VOCABULARY = Vocabulary.of(token for example in WITH_FEATURES for token in example.request.tokens())


def settings(merge: IdentitySettings | GatedSettings) -> ModelSettings:
    """A tiny model."""
    return ModelSettings(size=16, layers=1, reader_layers=1, heads=2, dropout=0.1, projection="no limit", merge=merge)


GATED = settings(GatedSettings(kind="gated"))


def random_predictor(of: ModelSettings) -> Predictor:
    """A model with other random weights than those that loading starts from."""
    return Predictor(model=build_model(of, VOCABULARY, seed=7), vocabulary=VOCABULARY)


@pytest.mark.spec("SAVED-1", "SAVED-2")
@pytest.mark.parametrize("of", [GATED, settings(IdentitySettings(kind="identity"))])
def test_a_loaded_model_gives_the_same_distances(of: ModelSettings, tmp_path: Path) -> None:
    """Nothing is passed to loading but the path. The gated model is also asked without features."""
    predictor = random_predictor(of)
    save_model(tmp_path / "new" / "model.pt", predictor, of)
    loaded = load_model(tmp_path / "new" / "model.pt")
    examples = [*EXAMPLES, *(WITH_FEATURES if of is GATED else [])]
    requests = [example.request for example in examples]
    assert loaded.predict_all(requests) == predictor.predict_all(requests)
    assert list(loaded.vocabulary) == list(VOCABULARY)


@pytest.mark.spec("SAVED-3")
def test_a_file_with_code_in_it_is_refused(tmp_path: Path) -> None:
    """A file from someone else can hold anything."""
    torch.save({"settings": print}, tmp_path / "model.pt")
    with pytest.raises(Exception, match="Weights only load failed"):
        load_model(tmp_path / "model.pt")


@pytest.mark.spec("SAVED-4")
def test_a_loaded_model_can_be_trained_further(tmp_path: Path) -> None:
    """Its weights change, and the file does not."""
    save_model(tmp_path / "model.pt", random_predictor(GATED), GATED)
    loaded = load_model(tmp_path / "model.pt")
    outcome = Training(
        model=loaded.model,
        examples=WITH_FEATURES,
        vocabulary=loaded.vocabulary,
        objective=RankingHinge(margin=0.2),
        course=RoundsByLength([example.request.input.length for example in WITH_FEATURES], batch_size=5, seed=0),
        rules=[],
        settings=FitSettings(rounds=1, seed=0, learning_rate=1e-3, weight_decay=0.0),
    ).run()
    request = WITH_FEATURES[0].request
    assert outcome.progress.steps == 2
    assert loaded.predict(request) != load_model(tmp_path / "model.pt").predict(request)
