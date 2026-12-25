"""Does all runs of an experiment, and shows the table.

  uv run python -m caspr.experiments.run experiments/sick.toml

It can be broken off and started again: finished runs are skipped, and an unfinished one goes on where it was.

The trained models are kept in runs/models, by the name of the run.

Spec: specs/experiments/run.md
"""

import argparse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from caspr.data.pairs import Dataset, Language
from caspr.experiments.saved import save_model
from caspr.experiments.settings import Experiment, RunSettings, read_experiment
from caspr.experiments.table import tables
from caspr.experiments.train import load, references, train
from caspr.experiments.version import Version, current_version, flat, run_name
from caspr.tracking.mlflow_tracker import MlflowTracker
from caspr.tracking.tracker import Tracker

RUNS = Path("runs")


def run_all(  # noqa: PLR0913, everything that a test replaces
    experiment: Experiment,
    *,
    version: Version,
    tracker: Tracker,
    folder: Path,
    read: Callable[[Language], Dataset] = load,
    show: Callable[[str], None] = print,
) -> None:
    """Do every run that isn't finished yet."""
    finished = {record.run for record in tracker.finished(experiment.name)}
    for number, settings in enumerate(experiment.runs, start=1):
        name = f"trial-{uuid.uuid4().hex[:12]}" if version.trial else run_name(settings, version.code)
        title = f"run {number} of {len(experiment.runs)}, {name}"
        if name in finished:
            show(f"{title}: already finished")
            continue
        show(f"{title}: starts")
        dataset = read(settings.data.language)
        _run(experiment, settings, dataset, name=name, version=version, tracker=tracker, folder=folder, show=show)


def _run(  # noqa: PLR0913, only called by the function above
    experiment: Experiment,
    settings: RunSettings,
    dataset: Dataset,
    *,
    name: str,
    version: Version,
    tracker: Tracker,
    folder: Path,
    show: Callable[[str], None],
) -> None:
    about = {"answers": experiment.answers, "depth": experiment.depth, "data": dataset.report()}
    log = tracker.start(experiment.name, name, {**flat(settings), **version.facts(), **about})

    def look(number: int, learned: float, new: float) -> None:
        log.score("training", learned, number=number)
        log.score("development", new, number=number)
        show(f"  round {number}: {learned:.1f} on training pairs, {new:.1f} on development")

    checkpoint, kept = folder / "unfinished" / f"{name}.ckpt", folder / "models" / f"{name}.pt"
    trained = train(dataset, settings, look=look, checkpoint=checkpoint)
    scores = {
        "test": trained.score(dataset.split("test")),
        **trained.score_word_pairs(),
        **references(dataset, language=settings.data.language),
    }
    for kind, score in scores.items():
        log.score(kind, score)
    save_model(kept, trained.predictor, settings.model)  # before the run counts as finished
    made = {f"{name} pairs": pairs.report() for name, pairs in trained.word_pairs.items()}
    log.finish(made | _outcome(trained.parameters, trained.outcome.reason, asdict(trained.outcome.progress)))
    checkpoint.unlink()
    show(f"  stopped for: {trained.outcome.reason}. {scores['test']:.1f} on test. The model is in {kept}")


def _outcome(parameters: int, reason: str, progress: Mapping[str, object]) -> dict[str, str]:
    return {"parameters": str(parameters), "stopped for": reason, **{name: str(x) for name, x in progress.items()}}


def main(arguments: Sequence[str] | None = None) -> None:
    """Do the runs of one file, and print the table."""
    parser = argparse.ArgumentParser(description="Do all runs of an experiment, and show the table.")
    parser.add_argument("file", type=Path, help="a file in experiments/")
    experiment = read_experiment(parser.parse_args(arguments).file)
    version = current_version(Path())
    if version.trial:
        print("There are uncommitted changes, so these runs are trials. They are recorded, but not put in a table.")
    tracker = MlflowTracker(RUNS / "runs.db")
    run_all(experiment, version=version, tracker=tracker, folder=RUNS)
    print(tables(experiment, tracker.finished(experiment.name)))


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    main()
