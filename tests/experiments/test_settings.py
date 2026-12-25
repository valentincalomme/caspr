"""Tests of reading experiments from files."""

from pathlib import Path

import pytest

from caspr.experiments.settings import (
    AdaptiveSettings,
    Experiment,
    FewWordPairs,
    GatedSettings,
    LimitSettings,
    NoWordPairs,
    read_experiment,
)

ROOT = Path(__file__).resolve().parents[2]
SICK = (ROOT / "experiments" / "sick.toml").read_text(encoding="utf-8")


def read(folder: Path, text: str) -> Experiment:
    """Read an experiment from this text."""
    (folder / "test.toml").write_text(text, encoding="utf-8")
    return read_experiment(folder / "test.toml")


@pytest.mark.spec("SETTINGS-5", "SETTINGS-6")
@pytest.mark.parametrize("path", sorted((ROOT / "experiments").glob("*.toml")), ids=lambda path: path.stem)
def test_every_experiment_can_be_read(path: Path) -> None:
    """The name is that of the file, so that its records can be found."""
    assert read_experiment(path).name == path.stem


@pytest.mark.spec("SETTINGS-3")
def test_every_combination_is_a_run(tmp_path: Path) -> None:
    """The last list changes fastest. Settings in a table are varied in a table as well."""
    text = SICK.replace("seed = [0]", "seed = [0, 1]\nmodel.dropout = [0, 0.5]").replace("dropout = 0.2\n", "")
    experiment = read(tmp_path, text)
    assert experiment.varied == ("seed", "model.dropout")
    assert [(run.seed, run.model.dropout) for run in experiment.runs] == [(0, 0.0), (0, 0.5), (1, 0.0), (1, 0.5)]


@pytest.mark.spec("SETTINGS-3")
def test_a_whole_part_can_be_varied(tmp_path: Path) -> None:
    """A model with features next to one without."""
    text = SICK.replace('[model.merge]\nkind = "identity"', "").replace(
        "seed = [0]", 'seed = [0]\nmodel.merge = [{ kind = "identity" }, { kind = "gated" }]'
    )
    assert read(tmp_path, text).runs[1].model.merge == GatedSettings(kind="gated")


@pytest.mark.spec("SETTINGS-3")
def test_word_pairs_and_the_sampler_can_be_varied(tmp_path: Path) -> None:
    """The comparison of SICK with and without word pairs is one line."""
    text = SICK.replace('[data.word_pairs]\nkind = "none"', "").replace(
        '[sampler]\nkind = "everything"',
        '[sampler]\nkind = "adaptive"\nsteps = 50\nwatched = 64\nwatch_from = 640\nminimum_share = 0.33',
    )
    text = text.replace(
        "seed = [0]", 'seed = [0]\ndata.word_pairs = [{ kind = "none" }, { kind = "few words", tasks = ["is a"] }]'
    )
    runs = read(tmp_path, text).runs
    assert [run.data.word_pairs for run in runs] == [
        NoWordPairs(kind="none"),
        FewWordPairs(kind="few words", tasks=("is a",)),
    ]
    assert runs[0].sampler == AdaptiveSettings(
        kind="adaptive", steps=50, watched=64, watch_from=640, minimum_share=0.33
    )


@pytest.mark.spec("SETTINGS-3", "SETTINGS-7")
def test_the_comparison_of_experiment_a_is_one_line(tmp_path: Path) -> None:
    """The same model without, with, and with shuffled features."""
    text = SICK.replace('[data.features]\nkind = "none" ', "[data.features]\n#").replace(
        'kind = "identity"', 'kind = "gated"'
    )
    text = text.replace("seed = [0]", 'seed = [0]\ndata.features.kind = ["none", "default", "shuffled"]')
    assert [run.data.features.kind for run in read(tmp_path, text).runs] == ["none", "default", "shuffled"]


def test_several_rules_can_end_a_run(tmp_path: Path) -> None:
    """They keep the order of the file, because the first one that applies is the reason."""
    text = SICK.replace("[vary]", '[[stop]]\nkind = "hours"\nlimit = 2\n\n[vary]')
    assert read(tmp_path, text).runs[0].stop[1] == LimitSettings(kind="hours", limit=2.0)


@pytest.mark.spec("SETTINGS-1", "SETTINGS-2", "SETTINGS-4", "SETTINGS-5", "SETTINGS-7")
@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("dropout = 0.2\n", "", r"missing: runs\[0\]\.model\.dropout"),
        ("dropout =", "drop_out = 0.1\ndropout =", r"unknown: runs\[0\]\.model\.drop_out"),
        ('answers = "nothing"\n', "", "missing: answers"),
        ('depth = "short"', 'depth = "tiny"', "depth has to be one of 'full', 'medium', 'short', got 'tiny'"),
        ("size = 128", "size = 128.0", r"model\.size has to be of type int, got 128\.0"),
        ("size = 128", "size = true", r"model\.size has to be of type int, got True"),
        ("dropout = 0.2", 'dropout = "high"', r"model\.dropout has to be of type float, got 'high'"),
        ('kind = "identity"', 'kind = "r-gcn"', r"model\.merge has to be of a kind: 'identity', 'gated'"),
        ("[[stop]]", "[stop]", r"stop has to be a list"),
        ("[data]", "[[data]]", r"data has to be a table"),
        ("seed = [0]", "seed = 0", r"vary\.seed needs a list of different values, got 0"),
        ("seed = [0]", "seed = []", r"vary\.seed needs a list"),
        ("seed = [0]", "seed = [1, 1]", r"vary\.seed needs a list"),
        ("seed = [0]", "seed = [0]\nmodel.size = [8]", "'size' is varied, so it can't have a fixed value as well"),
        ("seed = [0]", "", r"missing: runs\[0\]\.seed"),
        ("[data]", "[data", "test.toml: "),
        (
            '[data.features]\nkind = "none"',
            '[data.features]\nkind = "default"',
            "needs model.merge of the kind 'gated'",
        ),
        ("levels = 2", "levels = 0", r"data\.features\.levels has to be at least 1, got 0"),
    ],
)
def test_a_mistake_in_the_file_is_an_error(tmp_path: Path, old: str, new: str, problem: str) -> None:
    """The message names the file, the place and what is wrong."""
    assert old in SICK
    with pytest.raises(ValueError, match=problem) as error:
        read(tmp_path, SICK.replace(old, new))
    assert "test.toml" in str(error.value)
