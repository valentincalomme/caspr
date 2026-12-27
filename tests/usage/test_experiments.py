"""Comparing models. Shown in tutorial/experiments.md."""

import shutil
import tomllib
from pathlib import Path

import pytest

# --8<-- [start:run-imports]
from caspr.data.adapters import Adapter, Corpus, Take, TakeSegment
from caspr.data.sources import ListSource
from caspr.experiments.run import run_all
from caspr.experiments.settings import RunSettings, parse, read_experiment, to_toml
from caspr.experiments.table import tables
from caspr.experiments.version import Version
from caspr.tracking.tracker import MemoryTracker

# --8<-- [end:run-imports]


# --8<-- [start:pairs]
SENTENCES = (
    ("a dog runs", "an animal runs", "entailment"),
    ("a dog runs", "no dog runs", "contradiction"),
    ("a cat sleeps", "an animal sleeps", "entailment"),
    ("a cat sleeps", "a cat dreams", "neutral"),
    ("a bird sings", "no bird sings", "contradiction"),
    ("a bird sings", "a bird flies", "neutral"),
    ("a horse eats", "an animal eats", "entailment"),
    ("a horse eats", "a horse drinks", "neutral"),
)

animals = Corpus(
    name="animals",
    open=lambda: ListSource([dict(zip(("one", "other", "relation"), row, strict=True)) for row in SENTENCES]),
    adapter=Adapter(
        segments=(TakeSegment(key="one", into="premise"), TakeSegment(key="other", into="hypothesis")),
        labels=(Take(key="relation", into="entailment"),),
    ),
)
# --8<-- [end:pairs]


def test_read_an_experiment() -> None:
    """Every combination of what is swept is one run."""
    folder = Path(__file__).parent
    # --8<-- [start:read]
    experiment = read_experiment(folder / "animals.toml")

    assert experiment.swept == ("features", "seed")
    assert experiment.labels[0] == ("none", "0")
    assert len(experiment.runs) == 6
    assert experiment.runs[0].training.batch_size == 2
    # --8<-- [end:read]


def test_a_mistake_in_a_file_is_named(tmp_path: Path) -> None:
    """Nothing gets a silent default."""
    folder = tmp_path / "experiments"
    shutil.copytree(Path(__file__).parent, folder)
    path = folder / "animals.toml"
    path.write_text(path.read_text(encoding="utf-8").replace("batch_size", "batchsize"), encoding="utf-8")
    # --8<-- [start:mistake]
    with pytest.raises(ValueError, match=r"training\.batchsize: Unexpected keyword argument"):
        read_experiment(path)
    # --8<-- [end:mistake]


def test_write_a_run() -> None:
    """All settings of one run in one text."""
    experiment = read_experiment(Path(__file__).parent / "animals.toml")
    # --8<-- [start:write]
    text = to_toml(experiment.runs[0])

    assert "[model.encoder]" in text
    assert parse(RunSettings, tomllib.loads(text)) == experiment.runs[0]
    # --8<-- [end:write]


def test_do_all_runs(tmp_path: Path) -> None:
    """The same as the command, with other data and records in memory."""
    experiment = read_experiment(Path(__file__).parent / "animals.toml")
    # --8<-- [start:run]
    tracker = MemoryTracker()
    run_all(
        experiment,
        version=Version(commit="none", code="tutorial", trial=False),
        tracker=tracker,
        folder=tmp_path,
        read=lambda data, needs: animals.read(data.split, needs=needs),
    )
    table = tables(experiment, tracker.finished(experiment.name))

    assert table.startswith("animals, 6 of 6 runs")
    # --8<-- [end:run]
    assert all(f"\n| {kind} |" in table for kind in ("none", "default", "shuffled"))
