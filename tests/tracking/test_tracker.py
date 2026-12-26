"""Tests of keeping records. All of them run on every tracker."""

import uuid
from collections.abc import Callable
from pathlib import Path

import pytest
from mlflow import MlflowClient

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


def test_a_finished_run_can_be_read_back(tracker: Tracker) -> None:
    """With the facts from the start and the end, and the last score of every kind."""
    log = tracker.start("first", "a", {"model.size": "8"})
    log.score("development", 50, number=1)
    log.score("development", 60, number=2)
    log.score("test", 55.5)
    assert tracker.finished("first") == []
    log.finish({"stopped for": "rounds"})
    facts = {"model.size": "8", "stopped for": "rounds"}
    assert tracker.finished("first") == [
        Record(run_id=log.run_id, fingerprint="a", facts=facts, scores={"development": 60, "test": 55.5})
    ]
    assert tracker.finished("second") == []


def test_a_run_that_was_broken_off_keeps_its_record(tracker: Tracker) -> None:
    """The second start adds what the first did not write, and changes nothing. Another run gets a record of its own."""
    log = tracker.start("first", "a", {"seed": "0"})
    log.score("development", 50)
    tracker.start("first", "b", {"seed": "1"}).finish({})
    again = tracker.start("first", "a", {"seed": "7", "size": "8"})
    assert again.run_id == log.run_id
    again.score("test", 70)
    again.finish({})
    found = {record.fingerprint: record for record in tracker.finished("first")}
    assert found["a"].scores == {"development": 50, "test": 70}
    assert found["a"].facts == {"seed": "0", "size": "8"}
    assert found["b"].scores == {}
    assert len(tracker.finished("first")) == 2


def test_records_survive_the_program(tmp_path: Path) -> None:
    """A new tracker on the same file sees everything."""
    file = tmp_path / "runs.db"
    MlflowTracker(file).start("first", "a", {}).finish({})
    assert [record.fingerprint for record in MlflowTracker(file).finished("first")] == ["a"]


def test_long_series_are_read_in_parts(tmp_path: Path) -> None:
    """MLflow gives its records in pages. All of them are read, and the oldest is still first."""
    tracker = MlflowTracker(tmp_path / "runs.db", page_size=2)
    for run in "abcde":
        tracker.start("first", run, {}).finish({})
    assert [record.fingerprint for record in tracker.finished("first")] == list("abcde")


@pytest.mark.spec("RUN-8")
def test_run_ids_sort_by_time(tracker: Tracker) -> None:
    """Also of runs that start right after each other, and in different experiments."""
    made = [tracker.start(experiment, run, {}).run_id for run in "abcde" for experiment in ("first", "second")]
    assert made == sorted(made)
    assert len(set(made)) == 10
    assert {uuid.UUID(run_id).version for run_id in made} == {7}


def test_runs_that_others_recorded_are_left_alone(tmp_path: Path) -> None:
    """Such as those from before runs had an ID."""
    tracker = MlflowTracker(tmp_path / "runs.db")
    log = tracker.start("first", "a", {})
    log.finish({})
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'runs.db'}")
    known = client.get_experiment_by_name("first")
    assert known is not None
    client.set_terminated(client.create_run(known.experiment_id).info.run_id)
    assert [record.run_id for record in tracker.finished("first")] == [log.run_id]
