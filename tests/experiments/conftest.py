"""A made-up dataset and settings for a tiny model, for all tests of experiments."""

import pytest

from caspr.data.records import Choice, Dataset, Label, Origin, Record, Segment
from caspr.data.splits import Split, SplitPlan
from caspr.data.ten_pairs import PAIRS
from caspr.experiments.settings import (
    AttentionSettings,
    DataSettings,
    EverySettings,
    EverythingSettings,
    FeatureSettings,
    GatedSettings,
    LabelSettings,
    LoggingSettings,
    ModelSettings,
    NothingLeftSettings,
    RunSettings,
    TaskSettings,
    TrainingSettings,
    TransformerSettings,
)

SPLITS: tuple[Split, ...] = ("train", "dev", "test")


@pytest.fixture
def dataset() -> Dataset:
    """The same ten pairs for training, development and test."""
    records = tuple(
        Record(
            origin=Origin(source="made up", position=position),
            segments=(Segment(name="premise", text=premise), Segment(name="hypothesis", text=hypothesis)),
            labels=(Label("entailment", Choice(answer.value)), Label("language", Choice("english"))),
        )
        for position, (premise, hypothesis, answer) in enumerate(PAIRS)
    )
    return Dataset(splits=dict.fromkeys(SPLITS, records))


@pytest.fixture
def tiny_features() -> FeatureSettings:
    """Small vectors, and nothing declared."""
    return FeatureSettings(size=32, levels=1, merge=GatedSettings(kind="gated"), files={})


@pytest.fixture
def tiny_model() -> ModelSettings:
    """One layer of everything."""
    return ModelSettings(
        size=32,
        dropout=0.0,
        projection="tanh",
        segments="running on",
        encoder=TransformerSettings(kind="transformer", layers=1, heads=4),
        reader=AttentionSettings(kind="attention", layers=1, heads=4),
    )


@pytest.fixture
def tiny(tiny_features: FeatureSettings, tiny_model: ModelSettings) -> RunSettings:
    """Two rounds of a very small model."""
    return RunSettings(
        seed=0,
        features=tiny_features,
        model=tiny_model,
        tasks=TaskSettings(
            sampler=EverythingSettings(kind="everything"),
            data={
                "pairs": DataSettings(
                    source="made up", language="en", split=SplitPlan(train=60, dev=20, test=20, seed=0)
                )
            },
            named={
                "entailment": LabelSettings(
                    kind="label",
                    data="pairs",
                    concept="entailment",
                    space="relation",
                    metric="accuracy",
                    references=("word overlap",),
                )
            },
        ),
        training=TrainingSettings(
            rounds=2,
            batch_size=4,
            learning_rate=1e-3,
            weight_decay=0.05,
            epsilon=0.001,
            stop={"learned": NothingLeftSettings(kind="nothing left to learn")},
            metrics=EverySettings(every=1),
            checkpoints=EverySettings(every=1),
            logging=LoggingSettings(kind="mlflow", file="runs/runs.db"),
        ),
    )
