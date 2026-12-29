"""Adding a label to a trained model. Shown in tutorial/adapting.md."""

import shutil
from pathlib import Path

import pytest

# --8<-- [start:imports]
from caspr.data.adapters import Adapter, Corpus, Take, TakeSegment
from caspr.data.sources import ListSource
from caspr.experiments.run import run_all
from caspr.experiments.settings import Experiment, read_experiment
from caspr.experiments.table import tables
from caspr.experiments.version import Version
from caspr.tracking.tracker import MemoryTracker

# --8<-- [end:imports]

# --8<-- [start:sentences]
FOOD = ("apple", "pear", "cake", "soup", "bread", "egg", "melon", "bean", "rice", "plum")
ANIMALS = ("dog", "cat", "horse", "bird", "cow", "sheep", "goat", "duck", "mouse", "lion")
COLORS = ("red", "blue", "green", "white", "black", "pink", "grey", "brown", "yellow", "purple")

KNOWN = [
    *({"text": f"I eat my {food}", "kind": "food"} for food in FOOD),
    *({"text": f"we see a {animal}", "kind": "animal"} for animal in ANIMALS),
]
NEW = [{"text": f"paint it {color}", "kind": "color"} for color in COLORS]


def corpus(name: str) -> Corpus:
    """The sentences with this name in the settings."""
    return Corpus(
        name=name,
        open=lambda: ListSource(NEW if name == "colors" else KNOWN),
        adapter=Adapter(segments=(TakeSegment(key="text", into="text"),), labels=(Take(key="kind", into="kind"),)),
    )


# --8<-- [end:sentences]


# --8<-- [start:do]
def do(experiment: Experiment, folder: Path) -> MemoryTracker:
    """Do all runs, on the sentences above."""
    tracker = MemoryTracker()
    run_all(
        experiment,
        version=Version(commit="none", code="tutorial", trial=False),
        tracker=tracker,
        folder=folder,
        read=lambda data, needs: corpus(data.source).read(data.split, needs=needs),
    )
    return tracker


# --8<-- [end:do]


@pytest.mark.spec("ADAPT-7", "CONFIG-26", "CONFIG-27")
def test_add_a_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In five steps, which each change more than the one before."""
    settings, folder = Path(__file__).parent, tmp_path
    monkeypatch.chdir(folder)
    # --8<-- [start:first]
    [run] = do(read_experiment(settings / "kinds.toml"), folder).finished("kinds")
    shutil.copy(folder / "models" / f"{run.run_id}.pt", "kinds.pt")
    # --8<-- [end:first]
    # --8<-- [start:steps]
    experiment = read_experiment(settings / "colors.toml")
    assert experiment.swept == ("version", "seed")
    assert experiment.labels[0] == ("declared", "0")

    runs = do(experiment, folder).finished("colors")
    table = tables(experiment, runs)
    # --8<-- [end:steps]
    assert table.startswith("colors, 10 of 10 runs")
    # --8<-- [start:unchanged]
    known = {labels: run.scores["kind/test"] for labels, run in zip(experiment.labels, runs, strict=True)}
    assert known["declared", "0"] == known["placed", "0"] == known["tokens", "0"] == run.scores["kind/test"]
    # --8<-- [end:unchanged]
    assert all("new_kind/test" in other.scores for other in runs)
