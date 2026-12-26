"""Tests of preparing tasks, training on them and measuring speed, on a few made-up pairs."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Literal

import pytest
import torch

from caspr.data.pairs import Dataset, Language
from caspr.data.splits import SplitPlan
from caspr.experiments import speed
from caspr.experiments import train as module
from caspr.experiments.settings import (
    AdaptiveSettings,
    FeatureSettings,
    FewWordSettings,
    FileSettings,
    FixedMixSettings,
    LimitSettings,
    ModelSettings,
    RunSettings,
    SentencePairSettings,
)
from caspr.experiments.train import TaskData, Trained, prepare, train

TRANSLATION = FewWordSettings(kind="few words", metric="accuracy", relation="translation")
IS_A = FewWordSettings(kind="few words", metric="accuracy", relation="is a")


def quiet(*_: object) -> None:
    """Look at nothing."""


def run(dataset: Dataset, settings: RunSettings) -> tuple[Trained, dict[str, TaskData]]:
    """Prepare and train."""
    tasks = prepare(settings, read=lambda _: dataset)
    return train(tasks, settings, look=quiet), tasks


def test_a_run_learns_and_reports_along_the_way(dataset: Dataset, tiny: RunSettings, tiny_model: ModelSettings) -> None:
    """The three splits are the same here, so what is learned by heart is also right on the test."""
    looks: list[tuple[int, Mapping[str, float]]] = []
    settings = replace(
        tiny,
        model=replace(tiny_model, size=64, encoder=replace(tiny_model.encoder, layers=2)),
        training=replace(tiny.training, rounds=150, metrics=replace(tiny.training.metrics, every=20)),
    )
    tasks = prepare(settings, read=lambda _: dataset)
    trained = train(tasks, settings, look=lambda *look: looks.append(look))
    assert trained.outcome.reason == "nothing left to learn"
    assert trained.score(tasks["entailment"], "test") == 100
    assert looks[0][0] == 20
    assert looks[0][1]["entailment/training"] == looks[0][1]["entailment/development"]


def test_the_control_can_not_see_the_premise(dataset: Dataset, tiny: RunSettings) -> None:
    """Pairs with the same second sentence get the same answer."""
    task = tiny.tasks.named["entailment"]
    assert isinstance(task, SentencePairSettings)
    named = {"entailment": replace(task, segments="last")}
    trained, tasks = run(dataset, replace(tiny, tasks=replace(tiny.tasks, named=named)))
    same = [
        example
        for pair, example in zip(dataset.split("test"), tasks["entailment"].splits["test"], strict=True)
        if pair.hypothesis == "no dog runs"
    ]
    assert same[0].answer != same[1].answer
    one, other = (trained.predictor.predict(example.request).answer for example in same)
    assert one == other


def test_a_run_never_uses_the_test_pairs(dataset: Dataset, tiny: RunSettings) -> None:
    """Training goes just as well without them."""
    task = prepare(tiny, read=lambda _: dataset)["entailment"]
    without = {name: examples for name, examples in task.splits.items() if name != "test"}
    assert train({"entailment": replace(task, splits=without)}, tiny, look=quiet).outcome.reason == "rounds"


@pytest.mark.parametrize("kind", ["examples", "compute", "hours"])
def test_every_limit_can_be_set(
    kind: Literal["examples", "compute", "hours"], dataset: Dataset, tiny: RunSettings
) -> None:
    """A limit of almost nothing ends training after the first step, for that reason."""
    rules = {"limit": LimitSettings(kind=kind, limit=1e-9)}
    outcome = run(dataset, replace(tiny, training=replace(tiny.training, stop=rules)))[0].outcome
    assert (outcome.reason, outcome.progress.steps) == (kind, 1)


@pytest.mark.spec("CONFIG-9")
def test_features_have_a_size_of_their_own(
    dataset: Dataset, tiny: RunSettings, tiny_features: FeatureSettings, tiny_model: ModelSettings
) -> None:
    """A small model on large features, and the other way around."""
    for features, model in ((48, 16), (16, 48)):
        settings = replace(tiny, features=replace(tiny_features, size=features), model=replace(tiny_model, size=model))
        trained, tasks = run(dataset, settings)
        candidate = tasks["entailment"].splits["test"][0].request.candidates[0]
        assert trained.predictor.embedder(candidate).shape == (features,)


def with_words(settings: RunSettings) -> RunSettings:
    """The same run with two tasks about words next to it."""
    named = {**settings.tasks.named, "translation": TRANSLATION, "is a": IS_A}
    return replace(settings, tasks=replace(settings.tasks, named=named))


def with_features(tiny: RunSettings, *, shuffled: bool = False, levels: int = 1) -> RunSettings:
    """The same model every time, with something declared."""
    files = {name: FileSettings(shuffled=shuffled) for name in ("characters", "languages")}
    return with_words(replace(tiny, features=replace(tiny.features, files=files, levels=levels)))


def letters(tasks: Mapping[str, TaskData]) -> dict[str, set[str]]:
    """What the model is told about every letter of the test pairs."""
    placed = [token for example in tasks["entailment"].splits["test"] for token in example.request.input.tokens]
    return {str(one.token): {str(feature.token) for feature in one.token.features} for one in placed}


@pytest.mark.spec("CONFIG-10")
def test_a_run_gets_the_features_it_asks_for(dataset: Dataset, tiny: RunSettings) -> None:
    """In training as well as in the test, and also for the pairs of words."""
    (few, none), (more, default), (_, shuffled) = (
        run(dataset, settings)
        for settings in (with_words(tiny), with_features(tiny), with_features(tiny, shuffled=True))
    )
    assert not any(letters(none).values())
    assert {"letter:a", "sound:vowel"} <= letters(default)["character:a"]
    assert letters(shuffled)["character:a"] not in ({}, letters(default)["character:a"])
    assert default["is a"].splits["test"][0].request.input.tokens[0].token.features
    assert more.parameters > few.parameters


def test_a_letter_that_is_new_in_the_test_can_be_read(dataset: Dataset, tiny: RunSettings) -> None:
    """What is known about it helps, although it never occurred in training."""
    pairs = tuple(
        replace(pair, hypothesis="\u00e9\u00e9n hond") if pair.split == "test" else pair for pair in dataset.pairs
    )
    trained, tasks = run(replace(dataset, pairs=pairs), with_features(tiny, levels=2))
    assert 0 <= trained.score(tasks["entailment"], "test") <= 100


@pytest.mark.parametrize(
    "sampler",
    [
        None,
        FixedMixSettings(kind="uniform", steps=3, watched=8, watch_from=50),
        FixedMixSettings(kind="by size", steps=3, watched=8, watch_from=50),
        AdaptiveSettings(kind="adaptive", steps=3, watched=8, watch_from=50, minimum_share=0.33),
    ],
)
def test_word_pairs_are_trained_and_scored_next_to_sick(
    sampler: FixedMixSettings | AdaptiveSettings | None, dataset: Dataset, tiny: RunSettings
) -> None:
    """With every way to mix them. Each task gets a score of its own."""
    settings = with_words(tiny)
    settings = replace(settings, tasks=replace(settings.tasks, sampler=sampler or tiny.tasks.sampler))
    trained, tasks = run(dataset, settings)
    assert list(tasks) == ["entailment", "translation", "is a"]
    assert all(0 <= trained.score(task, "test") <= 100 for task in tasks.values())
    assert sampler is None or trained.outcome.progress.steps == 2 * 3


def test_a_task_without_development_examples_is_measured_on_training_only(tiny: RunSettings, dataset: Dataset) -> None:
    """A list of words can be too short for every split."""
    task = prepare(tiny, read=lambda _: dataset)["entailment"]
    looks: list[Mapping[str, float]] = []
    short = replace(task, splits={"train": task.splits["train"]})
    train({"entailment": short}, tiny, look=lambda _, scores: looks.append(scores))
    assert [set(scores) for scores in looks] == [{"entailment/training"}] * 2


def test_the_references_are_scored(dataset: Dataset, tiny: RunSettings) -> None:
    """Four of the ten made-up pairs are entailment."""
    references = prepare(tiny, read=lambda _: dataset)["entailment"].references
    assert references["most common answer"] == 40
    assert set(references) == {"most common answer", "word overlap"}


def test_sick_is_loaded_from_the_manifest(monkeypatch: pytest.MonkeyPatch, dataset: Dataset, tiny: RunSettings) -> None:
    """The file named in the manifest is the one that is read, in the language asked for."""
    asked: list[object] = []

    def read(path: str, *, language: Language, split: SplitPlan) -> Dataset:
        asked.extend([path.rpartition("/")[2], language, split])
        return dataset

    monkeypatch.setattr(module, "fetch", lambda source, _: source.address)
    assert str(module.file("conceptnet")).endswith("conceptnet-assertions-5.7.0.csv.gz")
    monkeypatch.setattr(module, "read_sick", read)
    task = tiny.tasks.named["entailment"]
    assert isinstance(task, SentencePairSettings)
    assert module.load(replace(task, data="sick", language="nl")) is dataset
    assert asked == ["SICK_NL.txt", "nl", task.split]
    with pytest.raises(ValueError, match="no data with the name 'made up'"):
        module.load(task)


def test_speed_is_measured_for_every_size(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dataset: Dataset
) -> None:
    """One line per size, with the time for a full run."""
    monkeypatch.setattr(speed, "prepare", lambda settings: prepare(settings, read=lambda _: dataset))
    monkeypatch.setattr(speed, "SIZES", ((16, 1), (32, 1)))
    speed.main()
    lines = capsys.readouterr().out.splitlines()
    assert [line.partition(" layers")[0] for line in lines] == ["16 x 1", "32 x 1"]
    assert all("40 rounds of SICK in " in line for line in lines)


def test_a_size_that_does_not_fit_is_reported(monkeypatch: pytest.MonkeyPatch, tiny: RunSettings) -> None:
    """The other sizes are still measured."""

    def too_large(*_: object, **__: object) -> None:
        raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(speed, "train", too_large)
    assert speed.measure({}, tiny, sizes=[(16, 1)], examples=1) == ["16 x 1 layers: does not fit"]
