"""Tests of the commands for SICK, on a few made-up pairs and tiny models."""

import pytest
import torch

from caspr.data.pairs import Dataset, Language, Origin, Pair
from caspr.data.splits import Split
from caspr.data.ten_pairs import PAIRS
from caspr.experiments import sick, speed
from caspr.experiments.sick import Settings
from caspr.training.stopping import MaxExamples, NothingLeftToLearn

SPLITS: tuple[Split, ...] = ("train", "dev", "test")
DATASET = Dataset(
    pairs=tuple(
        Pair(
            origin=Origin(source="made up", item=str(line), line=line, language="en"),
            split=split,
            premise=premise,
            hypothesis=hypothesis,
            answer=answer,
        )
        for split in SPLITS
        for line, (premise, hypothesis, answer) in enumerate(PAIRS)
    ),
    dropped=(),
)
TINY = Settings(size=32, layers=1, dropout=0.0, rounds=2, look_every=1)


def test_a_run_learns_and_reports_along_the_way() -> None:
    """The three splits are the same here, so what is learned by heart is also right on the test."""
    lines: list[str] = []
    settings = Settings(size=64, layers=2, dropout=0.0, rounds=150, batch_size=4, look_every=20)
    trained = sick.train(DATASET, settings, rules=[NothingLeftToLearn()], show=lines.append)
    assert trained.outcome.reason == "nothing left to learn"
    assert trained.score(DATASET.split("test")) == 100
    assert lines[0].startswith("round 20: ")


def test_the_control_can_not_see_the_premise() -> None:
    """Pairs with the same second sentence get the same answer."""
    trained = sick.train(DATASET, Settings(size=32, layers=1, hide_premise=True, rounds=1), rules=[])
    one, other = (pair for pair in DATASET.split("test") if pair.hypothesis == "no dog runs")
    assert one.premise != other.premise
    assert min(trained.score([pair]) for pair in (one, other)) == 0


def test_the_command_shows_model_and_references(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The model never stands alone: what gets there without a network is printed with it."""
    monkeypatch.setattr(sick, "load", lambda _: DATASET)
    sick.main(["--rounds", "1", "--size", "32", "--layers", "1"])
    printed = capsys.readouterr().out
    assert "stopped for: rounds, after 1 steps" in printed
    assert "most common answer: 40.0 on test" in printed
    assert "word overlap: " in printed
    assert printed.splitlines()[-1].startswith("model with 0.0M parameters: ")


def test_sick_is_loaded_from_the_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    """The file named in the manifest is the one that is read, in the language asked for."""
    asked: list[object] = []

    def read(path: str, *, language: Language) -> Dataset:
        asked.extend([path.rpartition("/")[2], language])
        return DATASET

    monkeypatch.setattr(sick, "fetch", lambda source, _: source.address)
    monkeypatch.setattr(sick, "read_sick", read)
    assert sick.load("nl") is DATASET
    assert asked == ["SICK_NL.txt", "nl"]


def test_speed_is_measured_for_every_size(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """One line per size, with the time for a full run."""
    monkeypatch.setattr(speed, "load", lambda _: DATASET)
    monkeypatch.setattr(speed, "SIZES", ((16, 1), (32, 1)))
    speed.main()
    lines = capsys.readouterr().out.splitlines()
    assert [line.partition(" layers")[0] for line in lines] == ["16 x 1", "32 x 1"]
    assert all("40 rounds of SICK in " in line for line in lines)


def test_a_size_that_does_not_fit_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other sizes are still measured."""

    def too_large(*_: object, **__: object) -> None:
        raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(speed, "train", too_large)
    assert speed.measure(DATASET, sizes=[(16, 1)], examples=1) == ["16 x 1 layers: does not fit"]


def test_a_run_never_uses_the_test_pairs() -> None:
    """Training goes just as well without them."""
    without = Dataset(pairs=DATASET.split("train") + DATASET.split("dev"), dropped=())
    assert sick.train(without, TINY, rules=[MaxExamples(limit=1)]).outcome.reason == "examples"
