"""Tests of training on SICK and of measuring speed, on a few made-up pairs."""

from dataclasses import replace
from typing import Literal

import pytest
import torch

from caspr.data.pairs import Dataset, Language
from caspr.experiments import speed
from caspr.experiments import train as module
from caspr.experiments.settings import (
    AdaptiveSettings,
    FeatureSettings,
    FewWordPairs,
    FixedMixSettings,
    GatedSettings,
    LimitSettings,
    RunSettings,
)
from caspr.experiments.train import train


def quiet(*_: object) -> None:
    """Look at nothing."""


def test_a_run_learns_and_reports_along_the_way(dataset: Dataset, tiny: RunSettings) -> None:
    """The three splits are the same here, so what is learned by heart is also right on the test."""
    looks: list[tuple[int, float, float]] = []
    settings = replace(
        tiny,
        model=replace(tiny.model, size=64, layers=2),
        training=replace(tiny.training, rounds=150, look_every=20),
    )
    trained = train(dataset, settings, look=lambda *look: looks.append(look))
    assert trained.outcome.reason == "nothing left to learn"
    assert trained.score(dataset.split("test")) == 100
    assert looks[0][0] == 20
    assert looks[0][1] == looks[0][2]


def test_the_control_can_not_see_the_premise(dataset: Dataset, tiny: RunSettings) -> None:
    """Pairs with the same second sentence get the same answer."""
    trained = train(dataset, replace(tiny, data=replace(tiny.data, segments="last")), look=quiet)
    one, other = (pair for pair in dataset.split("test") if pair.hypothesis == "no dog runs")
    assert one.answer != other.answer
    assert min(trained.score([pair]) for pair in (one, other)) == 0


def test_a_run_never_uses_the_test_pairs(dataset: Dataset, tiny: RunSettings) -> None:
    """Training goes just as well without them."""
    without = Dataset(pairs=dataset.split("train") + dataset.split("dev"), dropped=())
    assert train(without, tiny, look=quiet).outcome.reason == "rounds"


@pytest.mark.parametrize("kind", ["examples", "compute", "hours"])
def test_every_limit_can_be_set(
    kind: Literal["examples", "compute", "hours"], dataset: Dataset, tiny: RunSettings
) -> None:
    """A limit of almost nothing ends training after the first step, for that reason."""
    rule = LimitSettings(kind=kind, limit=1e-9)
    outcome = train(dataset, replace(tiny, stop=(rule,)), look=quiet).outcome
    assert (outcome.reason, outcome.progress.steps) == (kind, 1)


def test_the_merge_with_gates_can_be_chosen(dataset: Dataset, tiny: RunSettings) -> None:
    """It has the gates on top of everything else, so more parameters."""
    gated = replace(tiny, model=replace(tiny.model, merge=GatedSettings(kind="gated", levels=2)))
    assert train(dataset, gated, look=quiet).parameters > train(dataset, tiny, look=quiet).parameters


def with_features(tiny: RunSettings, kind: Literal["none", "default", "shuffled"], *, levels: int = 1) -> RunSettings:
    """The same model every time, with something else declared."""
    data = replace(
        tiny.data,
        features=FeatureSettings(kind=kind),
        word_pairs=FewWordPairs(kind="few words", tasks=("translation", "is a")),
    )
    return replace(tiny, data=data, model=replace(tiny.model, merge=GatedSettings(kind="gated", levels=levels)))


def letters(trained: module.Trained, dataset: Dataset) -> dict[str, set[str]]:
    """What the model is told about every letter of the test pairs."""
    placed = [token for example in trained.examples(dataset.split("test")) for token in example.request.input.tokens]
    return {str(one.token): {str(feature.token) for feature in one.token.features} for one in placed}


def test_a_run_gets_the_features_it_asks_for(dataset: Dataset, tiny: RunSettings) -> None:
    """In training as well as in the test, and also for the pairs of words."""
    none, default, shuffled = (
        train(dataset, with_features(tiny, kind), look=quiet) for kind in ("none", "default", "shuffled")
    )
    assert not any(letters(none, dataset).values())
    assert {"letter:a", "sound:vowel"} <= letters(default, dataset)["character:a"]
    assert letters(shuffled, dataset)["character:a"] not in ({}, letters(default, dataset)["character:a"])
    word = default.word_pairs["is a"].splits["test"][0].request.input.tokens[0].token
    assert word.features
    assert default.parameters == shuffled.parameters > none.parameters


def test_a_letter_that_is_new_in_the_test_can_be_read(dataset: Dataset, tiny: RunSettings) -> None:
    """It is known by default, although it never occurred in training."""
    trained = train(dataset, with_features(tiny, "default", levels=2), look=quiet)
    new = replace(dataset.split("test")[0], hypothesis="\u00e9\u00e9n hond")
    assert trained.score([new]) in {0, 100}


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
    data = replace(tiny.data, word_pairs=FewWordPairs(kind="few words", tasks=("translation", "is a")))
    trained = train(dataset, replace(tiny, data=data, sampler=sampler or tiny.sampler), look=quiet)
    assert set(trained.score_word_pairs()) == {"test translation", "test is a"}
    assert sampler is None or trained.outcome.progress.steps == 2 * 3


def test_the_references_are_scored(dataset: Dataset) -> None:
    """Four of the ten made-up pairs are entailment."""
    scores = module.references(dataset, language="en")
    assert scores["most common answer"] == 40
    assert set(scores) == {"most common answer", "word overlap"}


def test_sick_is_loaded_from_the_manifest(monkeypatch: pytest.MonkeyPatch, dataset: Dataset) -> None:
    """The file named in the manifest is the one that is read, in the language asked for."""
    asked: list[object] = []

    def read(path: str, *, language: Language) -> Dataset:
        asked.extend([path.rpartition("/")[2], language])
        return dataset

    monkeypatch.setattr(module, "fetch", lambda source, _: source.address)
    assert str(module.file("conceptnet")).endswith("conceptnet-assertions-5.7.0.csv.gz")
    monkeypatch.setattr(module, "read_sick", read)
    assert module.load("nl") is dataset
    assert asked == ["SICK_NL.txt", "nl"]


def test_speed_is_measured_for_every_size(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dataset: Dataset
) -> None:
    """One line per size, with the time for a full run."""
    monkeypatch.setattr(speed, "load", lambda _: dataset)
    monkeypatch.setattr(speed, "SIZES", ((16, 1), (32, 1)))
    speed.main()
    lines = capsys.readouterr().out.splitlines()
    assert [line.partition(" layers")[0] for line in lines] == ["16 x 1", "32 x 1"]
    assert all("40 rounds of SICK in " in line for line in lines)


def test_a_size_that_does_not_fit_is_reported(
    monkeypatch: pytest.MonkeyPatch, dataset: Dataset, tiny: RunSettings
) -> None:
    """The other sizes are still measured."""

    def too_large(*_: object, **__: object) -> None:
        raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(speed, "train", too_large)
    assert speed.measure(dataset, tiny, sizes=[(16, 1)], examples=1) == ["16 x 1 layers: does not fit"]
