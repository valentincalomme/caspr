"""Makes tables from the recorded runs.

uv run python -m caspr.experiments.table experiments/sick.toml
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean

from caspr.experiments.settings import Experiment, read_experiment
from caspr.experiments.version import fingerprint
from caspr.tracking.mlflow_tracker import MlflowTracker
from caspr.tracking.tracker import Record

REFERENCES = ("most common answer", "word overlap")


def records_of(experiment: Experiment) -> MlflowTracker:
    """Open the records where this experiment keeps them."""
    return MlflowTracker(Path(experiment.runs[0].training.logging.file))


def tables(experiment: Experiment, records: Sequence[Record]) -> str:
    """Return one Markdown table for every version of code and data."""
    by_code: dict[str, dict[tuple[str, ...], list[Record]]] = {}
    for record in records:
        code = record.facts["code"]
        prints = [fingerprint(settings, code) for settings in experiment.runs]
        # Trials have other fingerprints, and so do runs from before the file was changed
        if record.fingerprint in prints:
            labels = zip(experiment.swept, experiment.labels[prints.index(record.fingerprint)], strict=True)
            line = tuple(label for name, label in labels if name != "seed")
            by_code.setdefault(code, {}).setdefault(line, []).append(record)
    if not by_code:
        return f"{experiment.name}: no finished runs, apart from trials"
    return "\n\n".join(_table(experiment, code, lines) for code, lines in by_code.items())


def _table(experiment: Experiment, code: str, lines: Mapping[tuple[str, ...], Sequence[Record]]) -> str:
    """Give every task its columns: the average on its test, every seed, and the references that it has."""
    records = [record for found in lines.values() for record in found]
    tasks = dict.fromkeys(name for settings in experiment.runs for name in settings.tasks.named)
    scores = {name for record in records for name in record.scores}
    columns = [name for task in tasks for kind in ("test", *REFERENCES) if (name := f"{task}/{kind}") in scores]
    header = [name for name in experiment.swept if name != "seed"]
    rows = []
    for labels, found in lines.items():
        cells = [_cell(name, found) for name in columns]
        rows.append([*labels, *(part for cell in cells for part in cell)])
    for name in columns:
        header += [name, "every seed"] if name.endswith("/test") else [name]
    title = f"{experiment.name}, {len(records)} of {len(experiment.runs)} runs, code {code}"
    return "\n".join([title, "", *(f"| {' | '.join(row)} |" for row in (header, ["---"] * len(header), *rows))])


def _cell(name: str, records: Sequence[Record]) -> list[str]:
    """Return the average, and for a test also every seed. Not every line has every task."""
    found = [(record.facts["seed"], record.scores[name]) for record in records if name in record.scores]
    average = f"{mean(score for _, score in found):.1f}" if found else ""
    return (
        [average, ", ".join(f"{seed}: {score:.1f}" for seed, score in found)] if name.endswith("/test") else [average]
    )


def main(arguments: Sequence[str] | None = None) -> None:
    """Print the tables of one experiment."""
    parser = argparse.ArgumentParser(description="Show the recorded runs of an experiment.")
    parser.add_argument("file", type=Path, help="a file in experiments/")
    experiment = read_experiment(parser.parse_args(arguments).file)
    print(tables(experiment, records_of(experiment).finished(experiment.name)))


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    main()
