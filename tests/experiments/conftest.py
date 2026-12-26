"""A made-up dataset and settings for a tiny model, for all tests of experiments."""

import pytest

from caspr.data.pairs import Dataset, Origin, Pair
from caspr.data.splits import Split, SplitPlan
from caspr.data.ten_pairs import PAIRS
from caspr.experiments.settings import (
    AttentionSettings,
    EverySettings,
    EverythingSettings,
    FeatureSettings,
    GatedSettings,
    LoggingSettings,
    ModelSettings,
    NothingLeftSettings,
    RunSettings,
    SentencePairSettings,
    TaskSettings,
    TrainingSettings,
    TransformerSettings,
)

SPLITS: tuple[Split, ...] = ("train", "dev", "test")


@pytest.fixture
def dataset() -> Dataset:
    """The same ten pairs for training, development and test."""
    return Dataset(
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
            named={
                "entailment": SentencePairSettings(
                    kind="sentence pairs",
                    metric="accuracy",
                    data="made up",
                    language="en",
                    segments="all",
                    split=SplitPlan(kind="random", items="all", train=60, dev=20, test=20, seed=0),
                )
            },
        ),
        training=TrainingSettings(
            rounds=2,
            batch_size=4,
            learning_rate=1e-3,
            weight_decay=0.05,
            margin=0.0,
            stop={"learned": NothingLeftSettings(kind="nothing left to learn")},
            metrics=EverySettings(every=1),
            checkpoints=EverySettings(every=1),
            logging=LoggingSettings(kind="mlflow", file="runs/runs.db"),
        ),
    )
