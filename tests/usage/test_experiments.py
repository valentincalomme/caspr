"""Bringing your own data, and comparing models on it. Shown in tutorial/data.md and tutorial/experiments.md."""

import shutil
import tomllib
from pathlib import Path

# --8<-- [start:data-imports]
import pytest

from caspr.core.tokens import Token
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, HYPOTHESIS, NEUTRAL, PREMISE
from caspr.data.items import Dataset, Item, Label, Origin, divide
from caspr.data.segments import Segment, SegmentInput
from caspr.data.self_supervised import ChangedOrNot, shuffle_words
from caspr.data.splits import SplitPlan
from caspr.data.tasks import AskLabel, RenewedExamples, make_examples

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
def read_sentences(plan: SplitPlan) -> Dataset:
    """Turn the sentences into items, and give each a split."""
    items = [
        Item(
            origin=Origin(source="made up", item=str(line), line=line, language="en"),
            segments=(Segment(token=PREMISE, text=premise), Segment(token=HYPOTHESIS, text=hypothesis)),
            labels=(Label(field="entailment", value=answer),),
        )
        for line, (premise, hypothesis, answer) in enumerate(SENTENCES)
    ]
    return divide(items, plan)


# --8<-- [end:dataset]


def test_bring_your_own_data() -> None:
    """Items that share a text end up in the same split."""
    # --8<-- [start:splits]
    dataset = read_sentences(SplitPlan(train=50, dev=25, test=25, seed=0))
    assert {split: len(items) for split, items in dataset.splits.items()} == {"train": 4, "dev": 2, "test": 2}

    train, _, test = ({text for item in items for text in item.texts()} for items in dataset.splits.values())
    assert train.isdisjoint(test)
    # --8<-- [end:splits]
    # --8<-- [start:to-examples]
    entailment = AskLabel(
        task=Token(task="entailment"),
        field="entailment",
        candidates=dataset.values("entailment"),
        build=SegmentInput(),
    )
    shuffled = ChangedOrNot(task=Token(task="shuffled_words"), change=shuffle_words)

    items = dataset.splits["train"]
    examples = [*make_examples(entailment, items, seed="0"), *make_examples(shuffled, items, seed="0")]

    assert {str(example.request.task.token) for example in examples} == {"task:entailment", "task:shuffled_words"}
    assert {str(example.answer) for example in examples[4:]} == {"answer:yes", "answer:no"}
    # --8<-- [end:to-examples]
    # --8<-- [start:renewed]
    renewed = RenewedExamples(shuffled, items, seed="0")
    first, second, again = renewed.in_round(1), renewed.in_round(2), renewed.in_round(1)

    positions = range(len(renewed))
    assert [first(position) for position in positions] != [second(position) for position in positions]
    assert [first(position) for position in positions] == [again(position) for position in positions]
    # --8<-- [end:renewed]


def test_a_text_without_any_label() -> None:
    """And one with a label on one of its words."""
    # --8<-- [start:other-items]
    origin = Origin(source="made up", item="1", line=1, language="en")
    segments = (Segment(token=Token(segment="text"), text="wake me at nine"),)

    plain = Item(origin=origin, segments=segments)
    labeled = Item(
        origin=origin,
        segments=segments,
        labels=(
            Label(field="intent", value=Token(intent="set_alarm")),
            Label(field="slot", value=Token(slot="time"), start=11, end=15),
        ),
    )
    # --8<-- [end:other-items]
    assert plain.labels == ()
    assert labeled.about("slot")[0].value == Token(slot="time")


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
        read=lambda data: read_sentences(data.split),
    )
    table = tables(experiment, tracker.finished(experiment.name))

    assert table.startswith("animals, 6 of 6 runs")
    # --8<-- [end:run]
    assert all(f"\n| {kind} |" in table for kind in ("none", "default", "shuffled"))
