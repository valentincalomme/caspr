"""Bringing your own data, and comparing models on it. Shown in tutorial/data.md and tutorial/experiments.md."""

from pathlib import Path

import pytest

# --8<-- [start:data-imports]
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, NEUTRAL
from caspr.data.pairs import Dataset, Origin, Pair, pair_examples
from caspr.data.segments import SegmentInput
from caspr.data.splits import split_by_text

# --8<-- [end:data-imports]
# --8<-- [start:run-imports]
from caspr.experiments.run import run_all
from caspr.experiments.settings import read_experiment
from caspr.experiments.table import tables
from caspr.experiments.version import Version
from caspr.tracking.tracker import MemoryTracker

# --8<-- [end:run-imports]


# --8<-- [start:pairs]
SENTENCES = (
    ("a dog runs", "an animal runs", ENTAILMENT),
    ("a dog runs", "no dog runs", CONTRADICTION),
    ("a cat sleeps", "an animal sleeps", ENTAILMENT),
    ("a cat sleeps", "a cat dreams", NEUTRAL),
    ("a bird sings", "no bird sings", CONTRADICTION),
    ("a bird sings", "a bird flies", NEUTRAL),
    ("a horse eats", "an animal eats", ENTAILMENT),
    ("a horse eats", "a horse drinks", NEUTRAL),
)
# --8<-- [end:pairs]


# --8<-- [start:dataset]
def read_sentences() -> Dataset:
    """Turn the sentences into pairs, each with an origin and a split."""
    texts = [{premise, hypothesis} for premise, hypothesis, _ in SENTENCES]
    splits = split_by_text(texts, test=2, dev=2, seed=0)
    pairs = [
        Pair(
            origin=Origin(source="made up", item=str(line), line=line, language="en"),
            split=split,
            premise=premise,
            hypothesis=hypothesis,
            answer=answer,
        )
        for line, ((premise, hypothesis, answer), split) in enumerate(zip(SENTENCES, splits, strict=True))
    ]
    return Dataset(pairs=tuple(pairs), dropped=())


# --8<-- [end:dataset]


def test_bring_your_own_data() -> None:
    """Pairs that share a text end up in the same split."""
    # --8<-- [start:splits]
    dataset = read_sentences()
    assert [len(dataset.split(name)) for name in ("train", "dev", "test")] == [4, 2, 2]

    texts = {name: {pair.premise for pair in dataset.split(name)} for name in ("train", "dev", "test")}
    assert texts["train"].isdisjoint(texts["test"] | texts["dev"])
    # --8<-- [end:splits]
    # --8<-- [start:to-examples]
    examples = pair_examples(dataset.split("train"), build=SegmentInput())

    assert len(examples) == 4
    # --8<-- [end:to-examples]


def test_read_an_experiment() -> None:
    """Every combination of what is varied is one run."""
    folder = Path(__file__).parent
    # --8<-- [start:read]
    experiment = read_experiment(folder / "animals.toml")

    assert experiment.varied == ("seed", "data.features.kind")
    assert len(experiment.runs) == 6
    # --8<-- [end:read]


def test_reuse_settings() -> None:
    """Settings that belong together are in one file, and an experiment can compare such files."""
    folder = Path(__file__).parent
    # --8<-- [start:reuse]
    experiment = read_experiment(folder / "sizes.toml")

    assert experiment.varied == ("model.size", "model.heads", "seed")
    assert [(run.model.size, run.model.heads, run.seed) for run in experiment.runs] == [
        (16, 2, 0),
        (16, 2, 1),
        (64, 4, 0),
        (64, 4, 1),
    ]
    # --8<-- [end:reuse]


def test_a_mistake_in_a_file_is_named(tmp_path: Path) -> None:
    """Nothing gets a silent default."""
    text = (Path(__file__).parent / "animals.toml").read_text(encoding="utf-8")
    path = tmp_path / "animals.toml"
    path.write_text(text.replace("margin = 0.0\n", ""), encoding="utf-8")
    # --8<-- [start:mistake]
    with pytest.raises(ValueError, match=r"training\.margin: Field required"):
        read_experiment(path)
    # --8<-- [end:mistake]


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
        read=lambda language: read_sentences(),  # noqa: ARG005, there is one language only
    )
    table = tables(experiment, tracker.finished(experiment.name))

    assert table.startswith("animals, short depth, 6 of 6 runs")
    # --8<-- [end:run]
    assert all(f"\n| {kind} |" in table for kind in ("none", "default", "shuffled"))
