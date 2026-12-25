"""Tests of training on SICK and of measuring speed, on a few made-up pairs."""

from dataclasses import replace
from typing import Literal

import pytest
import torch

from caspr.data.pairs import Dataset, Language
from caspr.experiments import speed
from caspr.experiments import train as module
from caspr.experiments.settings import DataSettings, GatedSettings, LimitSettings, RunSettings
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
    trained = train(dataset, replace(tiny, data=DataSettings(language="en", segments="last")), look=quiet)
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
