"""Does all runs of an experiment, and shows the table.

  uv run python -m caspr.experiments.run experiments/sick.toml

It can be broken off and started again: finished runs are skipped, and an unfinished one goes on where it was.

The trained models are kept in runs/models, by the ID of the run, next to all settings of that run.

Spec: specs/experiments/run.md
"""

import argparse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from caspr.experiments.saved import save_model
from caspr.experiments.settings import Experiment, RunSettings, read_experiment, to_toml
from caspr.experiments.table import records_of, tables
from caspr.experiments.train import Read, TaskData, load, prepare, train
from caspr.experiments.version import Version, current_version, fingerprint, flat
from caspr.tracking.tracker import Tracker

RUNS = Path("runs")


def run_all(  # noqa: PLR0913, everything that a test replaces
    experiment: Experiment,
    *,
    version: Version,
    tracker: Tracker,
    folder: Path,
    read: Read = load,
    show: Callable[[str], None] = print,
) -> None:
    """Do every run that isn't finished yet."""
    finished = {record.fingerprint: record.run_id for record in tracker.finished(experiment.name)}
    for number, settings in enumerate(experiment.runs, start=1):
        # Two trials are never the same run, because nobody knows what was changed in between
        same = f"trial-{uuid.uuid4().hex}" if version.trial else fingerprint(settings, version.code)
        title = f"run {number} of {len(experiment.runs)}"
        if same in finished:
            show(f"{title}: already finished, as {finished[same]}")
            continue
        show(f"{title}: starts")
        tasks = prepare(settings, read=read)
        _run(experiment, settings, tasks, same=same, version=version, tracker=tracker, folder=folder, show=show)


def _run(  # noqa: PLR0913, only called by the function above
    experiment: Experiment,
    settings: RunSettings,
    tasks: Mapping[str, TaskData],
    *,
    same: str,
    version: Version,
    tracker: Tracker,
    folder: Path,
    show: Callable[[str], None],
) -> None:
    about: dict[str, str] = {"description": experiment.description}
    about |= {f"data {task}": data.report for task, data in tasks.items()}
    log = tracker.start(experiment.name, same, {**flat(settings), **version.facts(), **about})
    show(f"  its ID is {log.run_id}")

    def look(number: int, scores: Mapping[str, float]) -> None:
        for kind, score in scores.items():
            log.score(kind, score, number=number)
        show(f"  round {number}: {_written(scores)}")

    checkpoint, kept = folder / "unfinished" / f"{same}.ckpt", folder / "models" / f"{log.run_id}.pt"
    trained = train(tasks, settings, look=look, checkpoint=checkpoint)
    tested = {f"{task}/test": trained.score(data, "test") for task, data in tasks.items()}
    references = {f"{task}/{kind}": score for task, data in tasks.items() for kind, score in data.references.items()}
    for kind, score in (tested | references).items():
        log.score(kind, score)
    save_model(
        kept, trained.predictor, trained.start.features, trained.start.model
    )  # before the run counts as finished
    kept.with_suffix(".toml").write_text(to_toml(settings), encoding="utf-8")
    log.finish(_outcome(trained.parameters, trained.outcome.reason, asdict(trained.outcome.progress)))
    checkpoint.unlink(missing_ok=True)
    show(f"  stopped for: {trained.outcome.reason}. {_written(tested)}. The model is in {kept}")


def _written(scores: Mapping[str, float]) -> str:
    return ", ".join(f"{kind} {score:.1f}" for kind, score in scores.items())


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
    tracker = records_of(experiment)
    run_all(experiment, version=version, tracker=tracker, folder=RUNS)
    print(tables(experiment, tracker.finished(experiment.name)))


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    main()
