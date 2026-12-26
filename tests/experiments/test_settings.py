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
COMPLETE = (Path(__file__).parent / "complete.toml").read_text(encoding="utf-8")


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
    text = COMPLETE.replace("seed = [0]", "seed = [0, 1]\nmodel.dropout = [0, 0.5]").replace("dropout = 0.2\n", "")
    experiment = read(tmp_path, text)
    assert experiment.varied == ("seed", "model.dropout")
    assert [(run.seed, run.model.dropout) for run in experiment.runs] == [(0, 0.0), (0, 0.5), (1, 0.0), (1, 0.5)]


@pytest.mark.spec("SETTINGS-3")
def test_a_whole_part_can_be_varied(tmp_path: Path) -> None:
    """A model with features next to one without."""
    text = COMPLETE.replace('[model.merge]\nkind = "identity"', "").replace(
        "seed = [0]", 'seed = [0]\nmodel.merge = [{ kind = "identity" }, { kind = "gated" }]'
    )
    assert read(tmp_path, text).runs[1].model.merge == GatedSettings(kind="gated")


@pytest.mark.spec("SETTINGS-3")
def test_word_pairs_and_the_sampler_can_be_varied(tmp_path: Path) -> None:
    """The comparison of SICK with and without word pairs is one line."""
    text = COMPLETE.replace('[data.word_pairs]\nkind = "none"', "").replace(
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
    text = COMPLETE.replace('[data.features]\nkind = "none" ', "[data.features]\n#").replace(
        'kind = "identity"', 'kind = "gated"'
    )
    text = text.replace("seed = [0]", 'seed = [0]\ndata.features.kind = ["none", "default", "shuffled"]')
    assert [run.data.features.kind for run in read(tmp_path, text).runs] == ["none", "default", "shuffled"]


def test_several_rules_can_end_a_run(tmp_path: Path) -> None:
    """They keep the order of the file, because the first one that applies is the reason."""
    text = COMPLETE.replace("[vary]", '[[stop]]\nkind = "hours"\nlimit = 2\n\n[vary]')
    assert read(tmp_path, text).runs[0].stop[1] == LimitSettings(kind="hours", limit=2.0)


@pytest.mark.spec("SETTINGS-1", "SETTINGS-2", "SETTINGS-4", "SETTINGS-5", "SETTINGS-7")
@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("dropout = 0.2\n", "", r"model\.dropout: Field required"),
        ("dropout =", "drop_out = 0.1\ndropout =", r"model\.drop_out: Unexpected"),
        ('answers = "nothing"\n', "", "answers: Field required"),
        ('depth = "short"', 'depth = "tiny"', "depth: Input should be 'full', 'medium' or 'short', got 'tiny'"),
        ("size = 128", "size = 128.0", r"model\.size: Input should be a valid integer, got 128\.0"),
        ("size = 128", "size = true", r"model\.size: Input should be a valid integer, got True"),
        ("size = 128", "size = 2026-12-26", r"model\.size: Input should be a valid integer"),
        ("dropout = 0.2", 'dropout = "high"', r"model\.dropout: Input should be a valid number, got 'high'"),
        ('kind = "identity"', 'kind = "r-gcn"', r"model\.merge: .* expected tags: 'identity', 'gated'"),
        ('kind = "everything"', 'kind = "everything"\nsteps = 3', r"sampler\.steps: Unexpected"),
        ("[[stop]]", "[stop]", r"stop: Input should be a valid array"),
        ("[[stop]]", '[[stop]]\nkind = "hours"\nlimit = "x"\n[[stop]]', r"stop\[0\]\.limit: .* got 'x'"),
        ("[data]", "[[data]]", r"data: Input should be an object"),
        ("seed = [0]", "seed = 0", r"vary\.seed needs a list of different values, got 0"),
        ("seed = [0]", "seed = []", r"vary\.seed needs a list"),
        ("seed = [0]", "seed = [1, 1]", r"vary\.seed needs a list"),
        ("seed = [0]", "seed = [0]\nmodel.size = [8]", r"'model\.size' is varied, so nothing else in this file"),
        ("[vary]", "[[vary]]", "vary: should be a table"),
        ("seed = [0]", "", r"seed: Field required"),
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
    assert old in COMPLETE
    with pytest.raises(ValueError, match=problem) as error:
        read(tmp_path, COMPLETE.replace(old, new))
    assert "test.toml" in str(error.value)


GATED = '[model.merge]\nkind = "gated"'
IDENTITY = '[model.merge]\nkind = "identity"'


@pytest.fixture
def shared(tmp_path: Path) -> Path:
    """Files to use: everything that is in the complete one, two merges and two sizes."""
    everything = COMPLETE.split('depth = "short"')[1].split("[vary]")[0]
    parts = {
        "all": everything.replace(IDENTITY, ""),
        "merge/gated": GATED,
        "merge/identity": IDENTITY,
        "size/small": "[model]\nsize = 32\nheads = 4",
        "size/large": "[model]\nsize = 512\nheads = 8",
        "broken": "[model",
    }
    for name, text in parts.items():
        path = tmp_path / "parts" / f"{name}.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def using(files: str, rest: str) -> str:
    """The text of an experiment that uses these files."""
    return f'name = "x"\nanswers = "nothing"\ndepth = "short"\nuse = {files}\n{rest}'


@pytest.mark.spec("SETTINGS-8")
def test_the_same_settings_from_other_files_are_the_same_run(shared: Path) -> None:
    """Moving settings to another file doesn't make a finished run look new."""
    text = using('["all", "merge/identity"]', "vary.seed = [0]")
    assert read(shared, text).runs == read(shared, COMPLETE).runs


@pytest.mark.spec("SETTINGS-8")
def test_the_experiment_itself_comes_before_the_files_it_uses(shared: Path) -> None:
    """One other number doesn't need another file."""
    text = using('["all", "merge/identity"]', "seed = 3\nmodel.size = 64\nvary.model.dropout = [0.1]")
    [run] = read(shared, text).runs
    assert (run.seed, run.model.size, run.model.dropout, run.model.layers) == (3, 64, 0.1, 4)


@pytest.mark.spec("SETTINGS-9")
def test_files_can_be_varied(shared: Path) -> None:
    """What differs between the files is what the table shows."""
    experiment = read(shared, using('["all"]', '[vary]\nuse = ["merge/identity", "merge/gated"]\nseed = [0, 1]'))
    assert experiment.varied == ("model.merge.kind", "seed")
    assert [(run.model.merge.kind, run.seed) for run in experiment.runs] == [
        ("identity", 0),
        ("identity", 1),
        ("gated", 0),
        ("gated", 1),
    ]


@pytest.mark.spec("SETTINGS-9")
def test_a_varied_file_comes_before_one_that_is_used(shared: Path) -> None:
    """Several settings that belong together change together."""
    text = using('["all", "merge/identity"]', '[vary]\nuse = ["size/small", "size/large"]\nseed = [0]')
    experiment = read(shared, text)
    assert experiment.varied == ("model.size", "model.heads", "seed")
    assert [(run.model.size, run.model.heads) for run in experiment.runs] == [(32, 4), (512, 8)]


@pytest.mark.spec("SETTINGS-8", "SETTINGS-9")
@pytest.mark.parametrize(
    ("files", "rest", "problem"),
    [
        ('["merge/gated", "merge/identity"]', "", r"'model\.merge\.kind' is in two of the files"),
        ('["merge/other"]', "", r"use: there is no file .*other\.toml"),
        ('["broken"]', "", r"broken\.toml: Expected"),
        ('"all"', "", "use: Input should be a valid array, got 'all'"),
        ("[1]", "", r"use\[0\]: Input should be a valid string, got 1"),
        ('["all"]', f'vary.use = ["merge/gated"]\n{IDENTITY}', r"'model\.merge\.kind' is varied, so nothing else"),
        ('["all"]', 'vary.use = ["size/small"]\nvary.model.size = [8]', r"'model\.size' is varied, so nothing else"),
    ],
)
def test_a_mistake_in_the_use_of_files_is_an_error(shared: Path, files: str, rest: str, problem: str) -> None:
    """A setting that is quietly replaced would make two runs the same."""
    with pytest.raises(ValueError, match=problem):
        read(shared, using(files, rest))
