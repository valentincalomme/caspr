"""Tests of describing a run in four parts, and of reading experiments from files."""

import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.data.prepare import CHANGES
from caspr.experiments.settings import (
    AdaptiveSettings,
    ChangeName,
    Experiment,
    FeatureSettings,
    FewWordSettings,
    FileSettings,
    LabelSettings,
    LimitSettings,
    ModelSettings,
    RealWordSettings,
    RunSettings,
    SavedFeatureSettings,
    SavedModelSettings,
    TaskSettings,
    TrainingSettings,
    parse,
    read_experiment,
    to_toml,
)

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'name = "test"\ndescription = "a test"\n'
FILES = 'features = "none"\nmodel = "small"\ntasks = "sick"\ntraining = "until_learned"\n'


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """The files of the real experiments, to which a test can add its own."""
    for part in ("features", "model", "tasks", "training"):
        (tmp_path / part).symlink_to(ROOT / "experiments" / part)
    return tmp_path


def read(folder: Path, text: str) -> Experiment:
    """Read an experiment from this text."""
    (folder / "test.toml").write_text(HEAD + text, encoding="utf-8")
    return read_experiment(folder / "test.toml")


@pytest.mark.parametrize("path", sorted((ROOT / "experiments").glob("*.toml")), ids=lambda path: path.stem)
def test_every_experiment_can_be_read(path: Path) -> None:
    """The name is that of the file, so that its records can be found."""
    assert read_experiment(path).name == path.stem


@pytest.mark.parametrize("path", sorted((ROOT / "experiments").glob("*/*.toml")), ids=lambda path: path.stem)
def test_every_file_of_a_part_can_be_read(path: Path, folder: Path) -> None:
    """Also those that no experiment names yet."""
    files = FILES.replace(next(line for line in FILES.splitlines() if line.startswith(path.parent.name)), "")
    assert read(folder, f'{files}seed = 0\n{path.parent.name} = "{path.stem}"').runs


@pytest.mark.spec("CONFIG-1", "CONFIG-5")
def test_a_part_can_be_a_file_or_stand_in_the_experiment(folder: Path) -> None:
    """Both give the same run."""
    named = read(folder, FILES + "seed = 3").runs[0]
    for name, settings in (
        ("features", to_toml(named.features)),
        ("model", to_toml(named.model)),
        ("tasks", to_toml(named.tasks)),
        ("training", to_toml(named.training)),
    ):
        whole = [line.replace("[", f"[{name}.") if line.startswith("[") else line for line in settings.splitlines()]
        lines = [line for line in FILES.splitlines() if not line.startswith(name)]
        assert read(folder, "\n".join([*lines, "seed = 3", f"[{name}]", *whole])).runs == (named,)


@pytest.mark.spec("CONFIG-2")
@given(
    name=st.text(min_size=1),
    text=st.text(),
    size=st.integers(min_value=-(2**63), max_value=2**63 - 1),
    share=st.floats(allow_nan=False, allow_infinity=False),
)
def test_every_part_can_be_written_and_read_back(name: str, text: str, size: int, share: float) -> None:
    """With any name and any number, and with one of every kind of setting."""
    run = read_experiment(ROOT / "experiments" / "sick.toml").runs[0]
    assert isinstance(run.features, FeatureSettings)
    assert isinstance(run.model, ModelSettings)
    real = RealWordSettings(
        kind="real words",
        metric="accuracy",
        relation="is a",
        nouns=size,
        meaning="only",
        dutch_from=("wordnet", "conceptnet"),
        at_most=2,
    )
    sampler = AdaptiveSettings(kind="adaptive", steps=size, watched=1, watch_from=2, minimum_share=share)
    features = replace(
        run.features, files={name: FileSettings(path=text), "characters": FileSettings(shuffled=True)}, words="bare"
    )
    model = replace(run.model, size=size, dropout=share)
    tasks = TaskSettings(sampler=sampler, data=run.tasks.data, named={name: real, **run.tasks.named})
    training = replace(run.training, epsilon=share, stop={name: LimitSettings(kind="hours", limit=share)})
    changed = RunSettings(seed=size, features=features, model=model, tasks=tasks, training=training)
    assert parse(RunSettings, tomllib.loads(to_toml(changed))) == changed
    assert parse(FeatureSettings, tomllib.loads(to_toml(features))) == features
    assert parse(ModelSettings, tomllib.loads(to_toml(model))) == model
    old = SavedFeatureSettings(checkpoint=text, frozen="known", files=features.files, words="certain")
    trained = replace(changed, features=old, model=SavedModelSettings(checkpoint=text, frozen=("encoder", "reader")))
    assert parse(RunSettings, tomllib.loads(to_toml(trained))) == trained
    assert parse(TaskSettings, tomllib.loads(to_toml(tasks))) == tasks
    assert parse(TrainingSettings, tomllib.loads(to_toml(training))) == training


@pytest.mark.spec("CONFIG-4")
def test_describing_a_run_needs_no_torch() -> None:
    """So a file can be checked in a moment, on any machine."""
    code = "import sys, caspr.experiments.settings; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0  # noqa: S603, a fixed command


@pytest.mark.spec("CONFIG-6")
def test_an_override_changes_what_is_in_a_file(folder: Path) -> None:
    """The rest of the file stays. Settings that were left out can be given too."""
    text = f"{FILES}seed = 0\n[override]\nmodel.encoder.layers = 9\ntraining.epsilon = 0.3\n"
    text = text.replace('"none"', '"default"') + "features.files.languages.shuffled = true\n"
    [run] = read(folder, text).runs
    assert isinstance(run.model, ModelSettings)
    assert (run.model.encoder.layers, run.model.encoder.heads, run.training.epsilon) == (9, 4, 0.3)
    assert run.features.files == {"characters": FileSettings(), "languages": FileSettings(shuffled=True)}


@pytest.mark.spec("CONFIG-7")
def test_every_combination_is_a_run(folder: Path) -> None:
    """The last list changes fastest. Files, single settings and whole parts of a part can be swept."""
    text = f"""{FILES.replace('features = "none"', "")}
[sweep]
features = ["none", "shuffled"]
training.epsilon = [0.0, 0.2]
model.encoder = [{{ kind = "transformer", layers = 1, heads = 2 }}]
seed = [0, 1]
"""
    experiment = read(folder, text)
    assert experiment.swept == ("features", "training.epsilon", "model.encoder", "seed")
    assert experiment.labels[:3] == (
        ("none", "0.0", "transformer, 1, 2", "0"),
        ("none", "0.0", "transformer, 1, 2", "1"),
        ("none", "0.2", "transformer, 1, 2", "0"),
    )
    runs = [(to_toml(run.features).count("[files."), run.training.epsilon, run.seed) for run in experiment.runs]
    assert runs == [(files, epsilon, seed) for files in (0, 2) for epsilon in (0.0, 0.2) for seed in (0, 1)]


@pytest.mark.spec("CONFIG-26")
def test_settings_can_change_together(folder: Path) -> None:
    """Every version is combined with every seed. What a version doesn't give comes from the files."""
    text = """
tasks = "sick"
training = "until_learned"

[versions.first]
features = "none"
model = "small"
training.rounds = 0

[versions.second]
features = { checkpoint = "old.pt", new_answers = "averaged" }
model.checkpoint = "old.pt"

[sweep]
seed = [0, 1]
"""
    experiment = read(folder, text)
    assert experiment.swept == ("version", "seed")
    assert experiment.labels == (("first", "0"), ("first", "1"), ("second", "0"), ("second", "1"))
    first, _, second, _ = experiment.runs
    assert isinstance(first.model, ModelSettings)
    assert second.features == SavedFeatureSettings(checkpoint="old.pt", new_answers="averaged")
    assert second.model == SavedModelSettings(checkpoint="old.pt")
    assert (first.training.rounds, second.training.rounds > 0) == (0, True)
    assert first.tasks == second.tasks


def test_a_swept_list_fits_in_one_cell(folder: Path) -> None:
    """Also an empty one."""
    words = '{ kind = "real words", metric = "accuracy", relation = "is a", nouns = 9, meaning = "only", at_most = 1'
    text = f"{FILES}seed = 0\n[override.tasks.named]\nwords = {words} }}\n[sweep]\n"
    text += 'tasks.named.words.dutch_from = [["wordnet", "conceptnet"], []]'
    assert read(folder, text).labels == (("wordnet, conceptnet",), ("none",))


def test_an_extra_task_is_one_table(folder: Path) -> None:
    """SICK with word pairs is SICK and something more."""
    words = '[override.tasks.named.words]\nkind = "few words"\nmetric = "accuracy"\nrelation = "is a"'
    [run] = read(folder, f"{FILES}seed = 0\n{words}").runs
    assert list(run.tasks.named) == ["entailment", "words"]
    assert run.tasks.named["words"] == FewWordSettings(kind="few words", metric="accuracy", relation="is a")


@pytest.mark.spec("CONFIG-3", "CONFIG-6", "CONFIG-7", "CONFIG-8")
@pytest.mark.parametrize(
    ("rest", "problem"),
    [
        ("", "seed: Field required"),
        ("seed = 0\nsize = 3", "size: Unexpected keyword argument"),
        ("seed = 0\noverride.model.sise = 3", r"model\.sise: Unexpected keyword argument"),
        ("seed = 0\noverride.model.size = 128.0", r"model\.size: Input should be a valid integer, got 128\.0"),
        ("seed = 0\noverride.model.size = true", r"model\.size: Input should be a valid integer, got True"),
        ("seed = 0\noverride.model.size = 2026-12-26", r"model\.size: Input should be a valid integer"),
        ("seed = 0\noverride.model.dropout = 'high'", r"model\.dropout: Input should be a valid number, got 'high'"),
        ("seed = 0\noverride.tasks.sampler.steps = 3", r"tasks\.sampler\.steps: Unexpected"),
        ("seed = 0\noverride.tasks.sampler.kind = 'random'", r"tasks\.sampler: .* expected tags: 'everything'"),
        ("seed = 0\noverride.tasks.named.x = 3", r"tasks\.named\.x: Input should be"),
        ("seed = 0\noverride.features.levels = 0", r"features: levels has to be at least 1, got 0"),
        ("seed = 0\noverride.training.metrics.every = 0", r"training\.metrics: every has to be at least 1, got 0"),
        ("seed = 0\noverride = 3", "override: should be a table, got 3"),
        ("sweep = 3", "sweep: should be a table, got 3"),
        ("sweep.seed = 0", r"sweep\.seed needs a list of different values, got 0"),
        ("sweep.seed = []", r"sweep\.seed needs a list"),
        ("sweep.seed = [1, 1]", r"sweep\.seed needs a list"),
        ("seed = 0\nsweep.seed = [1]", "'seed' is swept, so nothing else in this file can give it"),
        ("sweep.seed = [1]\nsweep.model = ['small']", "'model' is swept, so nothing else"),
        (
            "sweep.seed = [1]\nsweep.model.encoder = [{}]\noverride.model.encoder.layers = 2",
            r"'model\.encoder' is swept, so nothing else",
        ),
        ("sweep.seed.x = [1]", "seed"),
        ("versions.a.seed = 1\nsweep.seed = [1]", "'seed' is swept, so nothing else in this file can give it"),
        ("seed = 0\nversions.a.seed = 1", "'seed' differs per version, so nothing else in this file can give it"),
        ("seed = 0\nversions.a.model = 'small'", "'model' differs per version, so nothing else"),
        (
            "seed = 0\nversions.a.model.size = 8\noverride.model.size = 4",
            r"'model\.size' differs per version, so nothing else",
        ),
        ("seed = 0\nversions.a = 3", r"versions\.a: should be a table, got 3"),
        ("seed = 0\nversions = 3", "versions: should be a table, got 3"),
        ("seed = 0\nversions.a.model.sise = 3", r"model\.sise: Unexpected keyword argument"),
        ("seed = [", r"test\.toml can't be read"),
    ],
)
def test_a_mistake_in_the_file_is_an_error(folder: Path, rest: str, problem: str) -> None:
    """The message names the file, the place and what is wrong."""
    with pytest.raises(ValueError, match=problem) as error:
        read(folder, FILES + rest)
    assert "test.toml" in str(error.value)


@pytest.mark.spec("CONFIG-3")
def test_a_file_that_does_not_exist_is_an_error(folder: Path) -> None:
    """The message has its whole path."""
    with pytest.raises(ValueError, match=r"there is no file .*large\.toml"):
        read(folder, FILES.replace("small", "large") + "seed = 0")


@pytest.mark.spec("CONFIG-12", "CONFIG-14")
@pytest.mark.parametrize(
    ("features", "model", "problem"),
    [
        ('checkpoint = "a.pt"\nsize = 3', None, r"features\.size: Unexpected keyword argument"),
        ('checkpoint = "a.pt"', 'checkpoint = "a.pt"\nsize = 3', r"model\.size: Unexpected keyword argument"),
        ('checkpoint = "a.pt"\nfrozen = "some"', None, r"features\.frozen: Input should be 'no', 'known' or 'all'"),
        ('checkpoint = "a.pt"', 'checkpoint = "b.pt"', "needs the features from the same checkpoint"),
        (None, 'checkpoint = "b.pt"', "needs the features from the same checkpoint"),
        ("size = 3", None, r"features\.levels: Field required"),
        ('checkpoint = "a.pt"\nnew_answers = "x"', None, r"new_answers: Input should be 'declared' or 'averaged'"),
    ],
)
def test_what_a_checkpoint_decides_can_not_be_given(
    folder: Path, features: str | None, model: str | None, problem: str
) -> None:
    """The same sizes would be of no use, and other ones would not fit."""
    tables = {name: table for name, table in (("features", features), ("model", model)) if table}
    lines = [line for line in FILES.splitlines() if line.split(" ")[0] not in tables]
    text = "\n".join([*lines, "seed = 0", *(f"[{name}]\n{table}" for name, table in tables.items())])
    with pytest.raises(ValueError, match=problem):
        read(folder, text)


@pytest.mark.spec("CONFIG-3")
def test_a_run_needs_a_task(tiny: RunSettings) -> None:
    """There would be nothing to learn."""
    with pytest.raises(ValueError, match="at least one task"):
        replace(tiny.tasks, named={})


@pytest.mark.spec("CONFIG-19")
def test_a_task_needs_data_that_is_described(tiny: RunSettings) -> None:
    """The error names both."""
    with pytest.raises(ValueError, match="'entailment' is on data 'pairs', which is not described"):
        replace(tiny.tasks, data={})


def test_every_change_can_be_chosen() -> None:
    """The names in the settings are those of the changes."""
    assert get_args(ChangeName.__value__) == tuple(CHANGES)


@pytest.mark.spec("CONFIG-3")
def test_what_may_be_left_out(tiny: RunSettings, tiny_features: FeatureSettings) -> None:
    """Only what marks an exception."""
    text = to_toml(replace(tiny, features=replace(tiny_features, files={"characters": FileSettings()})))
    short = text.replace("shuffled = false\n", "")
    optional = (
        *('train_records = "all"', 'dev_records = "all"', 'test_records = "all"', 'segments = "all"'),
        *("known = []", 'asked_of = "input"', "candidates = []", "given_away_by = []", 'references = ["word overlap"]'),
        *('space = "relation"', "hidden_keys = []", 'words = "no"'),
    )
    for line in optional:
        assert f"{line}\n" in short
        short = short.replace(f"{line}\n", "")
    task = parse(RunSettings, tomllib.loads(short)).tasks.named["entailment"]
    assert task == LabelSettings(kind="label", data="pairs", concept="entailment", metric="accuracy")
    required = [line for line in short.splitlines() if " = " in line]
    for line in required:
        with pytest.raises(ValueError, match=r"Field required|Unable to extract tag"):
            parse(RunSettings, tomllib.loads(short.replace(f"{line}\n", "", 1)))
