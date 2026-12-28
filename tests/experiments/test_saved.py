"""Tests of saving and loading a trained model."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
import torch
from torch import Tensor

from caspr.core.requests import Example
from caspr.core.vocabulary import Vocabulary, unknown_symbol, value_symbol
from caspr.data.features import Declare
from caspr.data.records import Dataset
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.build import build_model
from caspr.experiments.saved import features_of, load_model, save_model, start_model
from caspr.experiments.settings import (
    AddedSettings,
    AttentionSettings,
    FeatureSettings,
    FewWordSettings,
    FileSettings,
    GatedSettings,
    LabelSettings,
    MixedSettings,
    ModelPart,
    ModelSettings,
    OneMerge,
    OneReader,
    RunSettings,
    SavedFeatureSettings,
    SavedModelSettings,
    TransformerSettings,
    UngroupedSettings,
)
from caspr.experiments.train import Trained, prepare, train
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training

EXAMPLES = ten_pairs(build=SegmentInput())
WITH_FEATURES = [Declare(levels=2).example(example) for example in EXAMPLES]
VOCABULARY = Vocabulary.of(token for example in WITH_FEATURES for token in example.tokens())


FEATURES = FeatureSettings(size=12, levels=2, merge=GatedSettings(kind="gated"), files={})
MODEL = ModelSettings(
    size=16,
    dropout=0.1,
    projection="tanh",
    segments="running on",
    encoder=TransformerSettings(kind="transformer", layers=1, heads=2),
    reader=AttentionSettings(kind="attention", layers=1, heads=2),
)


@pytest.fixture
def predictor() -> Predictor:
    """A model with other random weights than those that loading starts from."""
    return Predictor(model=build_model(FEATURES, MODEL, VOCABULARY, seed=7), vocabulary=VOCABULARY)


@pytest.mark.spec("SAVED-1", "SAVED-2")
def test_a_loaded_model_gives_the_same_distances(predictor: Predictor, tmp_path: Path) -> None:
    """Nothing is passed to loading but the path. It is asked with and without features."""
    save_model(tmp_path / "new" / "model.pt", predictor, FEATURES, MODEL)
    loaded = load_model(tmp_path / "new" / "model.pt")
    requests = [example.requests()[0] for example in (*EXAMPLES, *WITH_FEATURES)]
    assert loaded.predict_all(requests) == predictor.predict_all(requests)
    assert list(loaded.vocabulary) == list(VOCABULARY)


@pytest.mark.spec("SAVED-3")
def test_a_file_with_code_in_it_is_refused(tmp_path: Path) -> None:
    """A file from someone else can hold anything."""
    torch.save({"settings": print}, tmp_path / "model.pt")
    with pytest.raises(Exception, match="Weights only load failed"):
        load_model(tmp_path / "model.pt")


@pytest.mark.spec("SAVED-4")
def test_a_loaded_model_can_be_trained_further(predictor: Predictor, tmp_path: Path) -> None:
    """Its weights change, and the file does not."""
    save_model(tmp_path / "model.pt", predictor, FEATURES, MODEL)
    loaded = load_model(tmp_path / "model.pt")
    outcome = Training(
        model=loaded.model,
        examples=WITH_FEATURES,
        vocabulary=loaded.vocabulary,
        objective=RankingHinge(epsilon=0.2),
        course=RoundsByLength([example.input.length for example in WITH_FEATURES], batch_size=5, seed=0),
        rules=[],
        settings=FitSettings(rounds=1, seed=0, learning_rate=1e-3, weight_decay=0.0),
    ).run()
    request = WITH_FEATURES[0].requests()[0]
    assert outcome.progress.steps == 2
    assert loaded.predict(request) != load_model(tmp_path / "model.pt").predict(request)


@pytest.fixture
def checkpoint(predictor: Predictor, tmp_path: Path) -> str:
    """The path of the model above."""
    save_model(tmp_path / "old.pt", predictor, FEATURES, MODEL)
    return str(tmp_path / "old.pt")


def weights_of(predictor: Predictor) -> dict[str, Tensor]:
    """A copy of all weights."""
    return {name: weight.detach().clone() for name, weight in predictor.model.state_dict().items()}


def changed(before: dict[str, Tensor], after: dict[str, Tensor]) -> set[str]:
    """The parts of the model with other weights than before. A table that grew is compared up to its old size."""
    return {
        ".".join(name.split(".")[:2]) if name.startswith("merge") else name.split(".")[0]
        for name, weight in after.items()
        if not weight[: len(before[name])].equal(before[name])
    }


def with_words(settings: RunSettings) -> RunSettings:
    """Add a task with languages, letters and answers that the checkpoint doesn't know."""
    words = FewWordSettings(kind="few words", metric="accuracy", relation="translation")
    return replace(settings, tasks=replace(settings.tasks, named={**settings.tasks.named, "translation": words}))


def prepare_words(settings: RunSettings, dataset: Dataset) -> Sequence[Example]:
    """Give what that task trains on."""
    return prepare(with_words(settings), read=lambda *_: dataset)["translation"].splits["train"]


def train_with_words(settings: RunSettings, dataset: Dataset, *, rounds: int = 2) -> Trained:
    """Train with that task as well."""
    settings = replace(with_words(settings), training=replace(settings.training, rounds=rounds))
    return train(prepare(settings, read=lambda *_: dataset), settings, look=lambda *_: None)


EVERYTHING = {"merge.embedding", "merge.gates", "merge.itself", "connector", "encoder", "reader", "projector"}


@pytest.mark.spec("CONFIG-13")
def test_saved_features_can_be_used_in_a_new_model_of_another_size(
    checkpoint: str, predictor: Predictor, tiny: RunSettings, tiny_model: ModelSettings
) -> None:
    """The vectors of tokens are those that were learned, and the rest is new."""
    settings = replace(tiny, features=SavedFeatureSettings(checkpoint=checkpoint), model=replace(tiny_model, size=20))
    start = start_model(settings)
    tokens = [token for example in WITH_FEATURES for token in example.targets[0].candidates]
    assert start.predictor.embedder.embed_all(tokens).equal(predictor.embedder.embed_all(tokens))
    assert (start.features, start.model.size) == (FEATURES, 20)


@pytest.mark.spec("CONFIG-12")
def test_a_whole_model_can_be_the_start(checkpoint: str, predictor: Predictor, tiny: RunSettings) -> None:
    """Before training it answers as it did."""
    whole = replace(
        tiny,
        features=SavedFeatureSettings(checkpoint=checkpoint),
        model=SavedModelSettings(checkpoint=checkpoint),
    )
    start = start_model(whole)
    requests = [example.requests()[0] for example in WITH_FEATURES]
    assert start.model == MODEL
    assert start.predictor.predict_all(requests) == predictor.predict_all(requests)


@pytest.mark.spec("CONFIG-12")
def test_other_files_can_be_declared_on_saved_features(checkpoint: str) -> None:
    """What is known is data, and not in the weights."""
    files = {"languages": FileSettings()}
    assert features_of(SavedFeatureSettings(checkpoint=checkpoint)) == FEATURES
    assert features_of(SavedFeatureSettings(checkpoint=checkpoint, files=files, levels=1)) == replace(
        FEATURES, files=files, levels=1
    )
    assert features_of(SavedFeatureSettings(checkpoint=checkpoint, words="bare")) == replace(FEATURES, words="bare")


@pytest.mark.spec("CONFIG-25")
@pytest.mark.parametrize(
    "merge", [GatedSettings(kind="gated"), UngroupedSettings(kind="ungrouped"), AddedSettings(kind="added")]
)
@pytest.mark.parametrize(
    "reader", [AttentionSettings(kind="attention", layers=1, heads=2), MixedSettings(kind="mixed", layers=1, heads=2)]
)
def test_every_version_can_be_trained_and_loaded(  # noqa: PLR0913, PLR0917, one fixture each
    merge: OneMerge,
    reader: OneReader,
    tiny: RunSettings,
    tiny_features: FeatureSettings,
    tiny_model: ModelSettings,
    dataset: Dataset,
    tmp_path: Path,
) -> None:
    """Two rounds, with features that have features."""
    features = replace(tiny_features, merge=merge, levels=2, files={"languages": FileSettings()})
    asked = tiny.tasks.named["entailment"]
    assert isinstance(asked, LabelSettings)
    task = replace(asked, known=("language",))
    settings = replace(
        tiny, features=features, model=replace(tiny_model, reader=reader), tasks=replace(tiny.tasks, named={"it": task})
    )
    tasks = prepare(settings, read=lambda *_: dataset)
    trained = train(tasks, settings, look=lambda *_: None)
    assert trained.outcome.progress.steps > 0
    save_model(tmp_path / "it.pt", trained.predictor, trained.start.features, trained.start.model)
    requests = [example.requests()[0] for example in tasks["it"].splits["test"]]
    loaded, before = load_model(tmp_path / "it.pt"), trained.predictor.predict_all(requests)
    for one, other in zip(loaded.predict_all(requests), before, strict=True):
        assert one.distances == pytest.approx(other.distances)


@pytest.mark.spec("CONFIG-15", "CONFIG-16", "FIT-18")
@pytest.mark.parametrize(
    ("features", "model", "learning"),
    [
        ("no", (), EVERYTHING),
        ("known", (), {"connector", "encoder", "reader", "projector"}),
        ("all", (), {"connector", "encoder", "reader", "projector"}),
        ("no", ("encoder", "reader"), EVERYTHING - {"encoder", "reader"}),
        ("known", ("connector", "encoder", "reader", "projector"), set()),
    ],
)
def test_what_is_frozen_stays_the_same(  # noqa: PLR0913, PLR0917, one fixture each
    features: Literal["no", "known", "all"],
    model: tuple[ModelPart, ...],
    learning: set[str],
    checkpoint: str,
    tiny: RunSettings,
    dataset: Dataset,
) -> None:
    """Also with weight decay, which changes weights without any gradient. New symbols learn, unless all are frozen."""
    settings = replace(
        tiny,
        features=SavedFeatureSettings(checkpoint=checkpoint, frozen=features, files={"characters": FileSettings()}),
        model=SavedModelSettings(checkpoint=checkpoint, frozen=model),
    )
    before = weights_of(load_model(Path(checkpoint)))
    trained = train_with_words(settings, dataset)
    after = weights_of(trained.predictor)
    rows = trained.predictor.vocabulary.unknown_rows()
    old = len(VOCABULARY)
    # What is unknown under a key is the average of all that is known, so new values do move that
    averages = sorted({row for row in rows.values() if row < old})
    if features == "known":
        after["merge.embedding.weight"][averages] = before["merge.embedding.weight"][averages]
    assert changed(before, after) == learning
    assert (len(trained.predictor.vocabulary) > old) == (features != "all")


@pytest.mark.spec("CONFIG-16", "ADAPT-6")
@pytest.mark.parametrize("new_answers", ["declared", "averaged"])
def test_only_new_symbols_learn_when_the_known_ones_are_frozen(
    new_answers: Literal["declared", "averaged"], checkpoint: str, tiny: RunSettings, dataset: Dataset
) -> None:
    """The second round still changes their rows, also of those that were placed, and nothing else can learn."""
    settings = replace(
        tiny,
        features=SavedFeatureSettings(checkpoint=checkpoint, frozen="known", new_answers=new_answers),
        model=SavedModelSettings(checkpoint=checkpoint, frozen=("connector", "encoder", "reader", "projector")),
    )
    one, two = (train_with_words(settings, dataset, rounds=rounds).predictor for rounds in (1, 2))
    first, second = (weights_of(predictor)["merge.embedding.weight"] for predictor in (one, two))
    assert first.shape == second.shape
    differ = (first != second).any(dim=1).nonzero().flatten().tolist()
    averages = set(two.vocabulary.unknown_rows().values())
    assert differ
    assert all(row >= len(VOCABULARY) or row in averages for row in differ)
    answers = [example.answers()[0] for example in prepare_words(settings, dataset)]
    assert {two.vocabulary.value(answer) for answer in answers} <= set(differ)


@pytest.mark.spec("CONFIG-28")
def test_a_new_answer_starts_where_its_examples_are(checkpoint: str, tiny: RunSettings, dataset: Dataset) -> None:
    """Without any training, the loaded model has one row more for each, and all else as it was."""
    settings = replace(
        tiny,
        features=SavedFeatureSettings(checkpoint=checkpoint, new_answers="averaged"),
        model=SavedModelSettings(checkpoint=checkpoint),
    )
    before, placed = load_model(Path(checkpoint)), train_with_words(settings, dataset, rounds=0).predictor
    examples = prepare_words(settings, dataset)
    new = {example.answers()[0] for example in examples}
    keys = {unknown_symbol(answer.key) for answer in new}
    assert set(placed.vocabulary) - set(before.vocabulary) == {value_symbol(answer) for answer in new} | keys
    assert not changed(weights_of(before), weights_of(placed))
    for answer in new:
        asked = [example.requests()[0] for example in examples if example.answers()[0] == answer]
        half = placed.embedder(answer).shape[0] // 2
        average = before.project_all(asked).mean(dim=0)
        torch.testing.assert_close(placed.embedder(answer)[half:], average[half:], atol=1e-4, rtol=0)
