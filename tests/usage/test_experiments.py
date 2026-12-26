"""Bringing your own data, and comparing models on it. Shown in tutorial/data.md and tutorial/experiments.md."""

import shutil
import tomllib
from pathlib import Path

import pytest

# --8<-- [start:data-imports]
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, NEUTRAL
from caspr.data.pairs import Dataset, Origin, Pair, pair_examples
from caspr.data.segments import SegmentInput
from caspr.data.splits import SplitPlan, split_by_text

# --8<-- [end:data-imports]
# --8<-- [start:run-imports]
from caspr.experiments.run import run_all
from caspr.experiments.settings import RunSettings, parse, read_experiment, to_toml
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
    labels = [answer.value for _, _, answer in SENTENCES]
    plan = SplitPlan(kind="random", items="all", train=50, dev=25, test=25, seed=0)
    splits = split_by_text(texts, labels, plan)
    pairs = [
        Pair(
            origin=Origin(source="made up", item=str(line), line=line, language="en"),
            split=split,
            premise=premise,
            hypothesis=hypothesis,
            answer=answer,
        )
        for line, ((premise, hypothesis, answer), split) in enumerate(zip(SENTENCES, splits, strict=True))
        if split is not None  # not taken, if the plan asks for fewer items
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
        read=lambda settings: read_sentences(),  # noqa: ARG005, there is only one dataset
    )
    table = tables(experiment, tracker.finished(experiment.name))

    assert table.startswith("animals, 6 of 6 runs")
    # --8<-- [end:run]
    assert all(f"\n| {kind} |" in table for kind in ("none", "default", "shuffled"))
