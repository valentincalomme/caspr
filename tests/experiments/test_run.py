"""Tests of doing, recording and tabulating the runs of an experiment, with a tiny model."""

import subprocess
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from caspr.data.records import Dataset
from caspr.evaluation.scores import accuracy
from caspr.experiments import run as module
from caspr.experiments import table
from caspr.experiments.run import run_all
from caspr.experiments.saved import load_model
from caspr.experiments.settings import (
    EverySettings,
    Experiment,
    FewWordSettings,
    FileSettings,
    ModelSettings,
    RunSettings,
    parse,
)
from caspr.experiments.table import tables
from caspr.experiments.train import prepare
from caspr.experiments.version import Version, current_version, fingerprint, flat
from caspr.tracking.tracker import MemoryTracker, RunLog, Tracker

VERSION = Version(commit="c0", code="v1", trial=False)
TRIAL = replace(VERSION, trial=True)


@pytest.fixture
def experiment(tiny: RunSettings, tiny_model: ModelSettings) -> Experiment:
    """Two sizes, with two seeds each."""
    runs = tuple(replace(tiny, seed=seed, model=replace(tiny_model, size=size)) for size in (16, 32) for seed in (0, 1))
    labels = tuple((str(size), str(seed)) for size in (16, 32) for seed in (0, 1))
    return Experiment(name="test", description="a test", swept=("model.size", "seed"), labels=labels, runs=runs)


class Runner:
    """Does an experiment, and keeps what was shown."""

    def __init__(self, dataset: Dataset, folder: Path, tracker: Tracker) -> None:
        """Never break off, unless told to."""
        self.dataset, self.folder, self.tracker = dataset, folder, tracker
        self.break_off_at = "never"

    def __call__(self, experiment: Experiment, version: Version = VERSION) -> list[str]:
        """Return the lines that were shown."""
        lines: list[str] = []

        def show(line: str) -> None:
            if self.break_off_at in line:
                raise KeyboardInterrupt
            lines.append(line)

        run_all(
            experiment,
            version=version,
            tracker=self.tracker,
            folder=self.folder,
            read=lambda *_: self.dataset,
            show=show,
        )
        return lines


@pytest.fixture
def runner(dataset: Dataset, tmp_path: Path) -> Runner:
    """A runner with a tracker in memory."""
    return Runner(dataset, tmp_path, MemoryTracker())


@pytest.mark.spec("RUN-1")
def test_finished_runs_are_skipped(experiment: Experiment, runner: Runner) -> None:
    """A new seed is done, and the four that were finished are not. New code does everything again."""
    assert sum(line.endswith("starts") for line in runner(experiment)) == 4
    longer = replace(experiment, runs=(*experiment.runs, replace(experiment.runs[0], seed=2)))
    assert sum("already finished, as " in line for line in runner(longer)) == 4
    assert sum(line.endswith("starts") for line in runner(experiment, replace(VERSION, code="v2"))) == 4


@pytest.mark.spec("RUN-3", "RUN-5", "RUN-6", "CONFIG-18")
def test_everything_about_a_run_is_recorded(experiment: Experiment, runner: Runner) -> None:
    """Enough to repeat it, and to say what came out."""
    words = FewWordSettings(kind="few words", metric="accuracy", relation="is a")
    named = {**experiment.runs[0].tasks.named, "is a": words}
    first = replace(experiment.runs[0], tasks=replace(experiment.runs[0].tasks, named=named))
    runner(replace(experiment, runs=(first,)))
    (record,) = runner.tracker.finished("test")
    assert flat(first).items() <= record.facts.items()
    assert record.facts["training.stop.learned.kind"] == "nothing left to learn"
    expected = {"commit", "code", "trial", "machine", "description", "stopped for", "steps", "hours"}
    assert expected <= set(record.facts)
    assert record.facts["description"] == "a test"
    kinds = ("training", "development", "test")
    assert set(record.scores) == {
        *(f"{task}/{kind}" for task in ("entailment", "is a") for kind in kinds),
        "entailment/most common answer",
        "entailment/word overlap",
        "is a/most common answer",
    }
    assert "test 36" in record.facts["data is a"]
    written = (runner.folder / "models" / f"{record.run_id}.toml").read_text(encoding="utf-8")
    assert parse(RunSettings, tomllib.loads(written)) == first


@pytest.mark.spec("RUN-2")
def test_a_run_that_was_broken_off_goes_on(
    experiment: Experiment, runner: Runner, tmp_path: Path, dataset: Dataset
) -> None:
    """The second start does only the last of the two rounds, and gives the scores of an unbroken run."""
    one = replace(experiment, runs=experiment.runs[:1])
    unbroken = Runner(dataset, tmp_path / "other", MemoryTracker())
    unbroken(one)
    runner.break_off_at = "round 2"
    with pytest.raises(KeyboardInterrupt):
        runner(one)
    assert not runner.tracker.finished("test")
    assert len(list(tmp_path.glob("unfinished/*.ckpt"))) == 1
    runner.break_off_at = "round 1"
    assert any("round 2" in line for line in runner(one))
    assert runner.tracker.finished("test")[0].scores == unbroken.tracker.finished("test")[0].scores
    assert not list(tmp_path.glob("unfinished/*.ckpt"))


@pytest.mark.spec("RUN-7")
@pytest.mark.parametrize("version", [VERSION, TRIAL])
def test_the_trained_model_is_kept(
    experiment: Experiment, runner: Runner, tmp_path: Path, dataset: Dataset, version: Version
) -> None:
    """Loaded again, it gets the score on the test pairs that was recorded."""
    runner(replace(experiment, runs=experiment.runs[:1]), version)
    (record,) = runner.tracker.finished("test")
    predictor = load_model(tmp_path / "models" / f"{record.run_id}.pt")
    test = prepare(experiment.runs[0], read=lambda *_: dataset)["entailment"].splits["test"]
    given = [prediction.answer for prediction in predictor.predict_all([example.requests()[0] for example in test])]
    assert accuracy(given, [example.answers()[0] for example in test]) == record.scores["entailment/test"]


@pytest.mark.spec("RUN-4")
def test_trials_are_recorded_but_do_not_count(experiment: Experiment, runner: Runner) -> None:
    """The same trial twice is two records, and there is no table."""
    one = replace(experiment, runs=experiment.runs[:1])
    for _ in range(2):
        assert runner(one, TRIAL)[0].endswith("starts")
    records = runner.tracker.finished("test")
    assert [record.facts["trial"] for record in records] == ["True", "True"]
    assert tables(one, records) == "test: no finished runs, apart from trials"


def record(tracker: Tracker, settings: RunSettings, *, code: str, test: float) -> None:
    """Record a made-up result."""
    log: RunLog = tracker.start("test", fingerprint(settings, code), {**flat(settings), "code": code})
    for name, score in {"test": test, "most common answer": 50, "word overlap": 70}.items():
        log.score(f"entailment/{name}", score)
    log.finish({})


def test_a_table_is_exactly_this(experiment: Experiment) -> None:
    """Two versions of the code, of which the second has one run. Settings that are not in the file are left out."""
    tracker = MemoryTracker()
    for settings, test in zip(experiment.runs, (60, 61, 70, 74), strict=True):
        record(tracker, settings, code="v1", test=test)
    record(tracker, experiment.runs[0], code="v2", test=80)
    record(tracker, replace(experiment.runs[0], seed=9), code="v1", test=99)
    assert tables(experiment, tracker.finished("test")).splitlines() == [
        "test, 4 of 4 runs, code v1",
        "",
        "| model.size | entailment/test | every seed | entailment/most common answer | entailment/word overlap |",
        "| --- | --- | --- | --- | --- |",
        "| 16 | 60.5 | 0: 60.0, 1: 61.0 | 50.0 | 70.0 |",
        "| 32 | 72.0 | 0: 70.0, 1: 74.0 | 50.0 | 70.0 |",
        "",
        "test, 1 of 4 runs, code v2",
        "",
        "| model.size | entailment/test | every seed | entailment/most common answer | entailment/word overlap |",
        "| --- | --- | --- | --- | --- |",
        "| 16 | 80.0 | 0: 80.0 | 50.0 | 70.0 |",
    ]


def test_every_task_has_its_own_columns(tiny: RunSettings) -> None:
    """A run without a task leaves its cells empty."""
    words = FewWordSettings(kind="few words", metric="accuracy", relation="is a")
    both = replace(tiny, tasks=replace(tiny.tasks, named={**tiny.tasks.named, "is a": words}))
    experiment = Experiment(
        name="test",
        description="a test",
        swept=("tasks",),
        labels=(("sick",), ("both",)),
        runs=(tiny, both),
    )
    tracker = MemoryTracker()
    for settings in experiment.runs:
        record(tracker, settings, code="v1", test=60)
    tracker.start("test", fingerprint(both, "v1"), {}).score("is a/test", 90)
    lines = tables(experiment, tracker.finished("test")).splitlines()
    assert lines[2].endswith("| entailment/word overlap | is a/test | every seed |")
    assert lines[4:] == [
        "| sick | 60.0 | 0: 60.0 | 50.0 | 70.0 |  |  |",
        "| both | 60.0 | 0: 60.0 | 50.0 | 70.0 | 90.0 | 0: 90.0 |",
    ]


@pytest.mark.spec("CONFIG-17")
def test_what_is_kept_along_the_way_does_not_make_another_run(tiny: RunSettings) -> None:
    """Measuring more often doesn't repeat what is finished. Another epsilon does."""
    often = replace(tiny.training, metrics=EverySettings(every=7), checkpoints=EverySettings(every=7))
    other = replace(tiny.training, epsilon=0.5)
    name = fingerprint(tiny, "v1")
    assert fingerprint(replace(tiny, training=often), "v1") == name
    assert fingerprint(replace(tiny, training=other), "v1") != name


@pytest.mark.spec("RUN-1")
def test_another_text_in_a_file_with_features_makes_another_run(tiny: RunSettings, tmp_path: Path) -> None:
    """The settings are the same, and what the model is told is not."""
    path = tmp_path / "own.toml"
    settings = replace(tiny, features=replace(tiny.features, files={"own": FileSettings(path=str(path))}))
    path.write_text('"fruit:apple" = ["color:red"]', encoding="utf-8")
    before = fingerprint(settings, "v1")
    path.write_text('"fruit:apple" = ["color:green"]', encoding="utf-8")
    assert fingerprint(settings, "v1") != before


@pytest.mark.spec("RUN-4")
def test_a_change_in_the_code_makes_a_trial(tmp_path: Path) -> None:
    """A change in a document does not, and gives no other version of the code either."""

    def git(*arguments: str) -> None:
        identity = ("-c", "user.name=Nobody", "-c", "user.email=nobody@example.org", "-c", "commit.gpgsign=false")
        subprocess.run(["git", *identity, *arguments], cwd=tmp_path, check=True, capture_output=True)  # noqa: S603, S607

    for name in ("src/a.py", "experiments/a.toml", "uv.lock", "data/manifest.toml", "docs/a.md"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("one", encoding="utf-8")
    git("init")
    git("add", ".")
    git("commit", "-m", "one")
    first = current_version(tmp_path)
    assert not first.trial
    (tmp_path / "docs/a.md").write_text("two", encoding="utf-8")
    assert not current_version(tmp_path).trial
    git("commit", "-am", "two")
    second = current_version(tmp_path)
    assert (first.code == second.code, first.commit == second.commit) == (True, False)
    (tmp_path / "src/a.py").write_text("two", encoding="utf-8")
    assert current_version(tmp_path).trial
    git("commit", "-am", "three")
    assert current_version(tmp_path).code != first.code


@pytest.mark.parametrize("trial", [True, False])
def test_the_commands_run_a_file_and_show_the_table(  # noqa: PLR0913, PLR0917, one fixture each
    trial: bool,  # noqa: FBT001, a parameter of the test
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dataset: Dataset,
    experiment: Experiment,
) -> None:
    """With the real tracker, in another folder."""
    monkeypatch.chdir(tmp_path)
    one = replace(experiment, runs=experiment.runs[:1])
    for part in (module, table):
        monkeypatch.setattr(part, "read_experiment", lambda _: one)
    monkeypatch.setattr(module, "current_version", lambda _: replace(VERSION, trial=trial))
    monkeypatch.setattr(run_all, "__kwdefaults__", {**(run_all.__kwdefaults__ or {}), "read": lambda *_: dataset})
    module.main(["some.toml"])
    shown = capsys.readouterr().out
    assert ("these runs are trials" in shown) == trial
    assert ("1 of 1 runs" in shown) != trial
    table.main(["some.toml"])
    assert capsys.readouterr().out in shown
