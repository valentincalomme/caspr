"""A made-up dataset and settings for a tiny model, for all tests of experiments."""

import pytest

from caspr.data.pairs import Dataset, Origin, Pair
from caspr.data.splits import Split
from caspr.data.ten_pairs import PAIRS
from caspr.experiments.settings import (
    DataSettings,
    EverythingSettings,
    FeatureSettings,
    IdentitySettings,
    ModelSettings,
    NothingLeftSettings,
    NoWordPairs,
    RunSettings,
    TrainingSettings,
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
def tiny() -> RunSettings:
    """Two rounds of a very small model."""
    return RunSettings(
        seed=0,
        data=DataSettings(
            language="en",
            segments="all",
            features=FeatureSettings(kind="none", levels=1),
            word_pairs=NoWordPairs(kind="none"),
        ),
        model=ModelSettings(
            size=32,
            layers=1,
            reader_layers=1,
            heads=4,
            dropout=0.0,
            projection="no limit",
            merge=IdentitySettings(kind="identity"),
        ),
        sampler=EverythingSettings(kind="everything"),
        training=TrainingSettings(
            rounds=2, batch_size=4, learning_rate=1e-3, weight_decay=0.05, margin=0.2, look_every=1
        ),
        stop=(NothingLeftSettings(kind="nothing left to learn"),),
    )
