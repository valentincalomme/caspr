"""Tests of keeping records. All of them run on every tracker."""

from collections.abc import Callable
from pathlib import Path

import pytest

from caspr.tracking.mlflow_tracker import MlflowTracker
from caspr.tracking.tracker import MemoryTracker, Record, Tracker


def in_memory(_: Path) -> Tracker:
    """The one for tests."""
    return MemoryTracker()


def in_file(folder: Path) -> Tracker:
    """The one we use."""
    return MlflowTracker(folder / "new folder" / "runs.db")


@pytest.fixture(params=[in_memory, in_file])
def tracker(request: pytest.FixtureRequest, tmp_path: Path) -> Tracker:
    """Every tracker, without records."""
    make: Callable[[Path], Tracker] = request.param
    return make(tmp_path)


@pytest.mark.spec("TRACKER-1", "TRACKER-2", "TRACKER-4", "TRACKER-6")
def test_a_finished_run_can_be_read_back(tracker: Tracker) -> None:
    """With the facts from the start and the end, and the last score of every kind."""
    log = tracker.start("first", "a", {"model.size": "8"})
    log.score("development", 50, number=1)
    log.score("development", 60, number=2)
    log.score("test", 55.5)
    assert tracker.finished("first") == []
    log.finish({"stopped for": "rounds"})
    facts = {"model.size": "8", "stopped for": "rounds"}
    assert tracker.finished("first") == [Record(run="a", facts=facts, scores={"development": 60, "test": 55.5})]
    assert tracker.finished("second") == []


@pytest.mark.spec("TRACKER-3", "TRACKER-6")
def test_a_run_that_was_broken_off_keeps_its_record(tracker: Tracker) -> None:
    """The second start adds what the first did not write, and changes nothing. Another run gets a record of its own."""
    tracker.start("first", "a", {"seed": "0"}).score("development", 50)
    tracker.start("first", "b", {"seed": "1"}).finish({})
    again = tracker.start("first", "a", {"seed": "7", "size": "8"})
    again.score("test", 70)
    again.finish({})
    found = {record.run: record for record in tracker.finished("first")}
    assert found["a"].scores == {"development": 50, "test": 70}
    assert found["a"].facts == {"seed": "0", "size": "8"}
    assert found["b"].scores == {}
    assert len(tracker.finished("first")) == 2


@pytest.mark.spec("TRACKER-5")
def test_records_survive_the_program(tmp_path: Path) -> None:
    """A new tracker on the same file sees everything."""
    file = tmp_path / "runs.db"
    MlflowTracker(file).start("first", "a", {}).finish({})
    assert [record.run for record in MlflowTracker(file).finished("first")] == ["a"]


@pytest.mark.spec("TRACKER-1")
def test_long_series_are_read_in_parts(tmp_path: Path) -> None:
    """MLflow gives its records in pages. All of them are read, and the oldest is still first."""
    tracker = MlflowTracker(tmp_path / "runs.db", page_size=2)
    for run in "abcde":
        tracker.start("first", run, {}).finish({})
    assert [record.run for record in tracker.finished("first")] == list("abcde")
