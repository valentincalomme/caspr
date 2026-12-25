"""Makes tables from the recorded runs.

  uv run python -m caspr.experiments.table experiments/sick.toml

Spec: specs/experiments/table.md
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean

from caspr.experiments.settings import Experiment, read_experiment
from caspr.experiments.version import run_name
from caspr.tracking.mlflow_tracker import MlflowTracker
from caspr.tracking.tracker import Record

REFERENCES = ("most common answer", "word overlap")


def tables(experiment: Experiment, records: Sequence[Record]) -> str:
    """Return one Markdown table for every version of code and data."""
    by_code: dict[str, list[Record]] = {}
    for record in records:
        code = record.facts["code"]
        # Trials have other names, and so do runs from before the file was changed
        if record.run in {run_name(settings, code) for settings in experiment.runs}:
            by_code.setdefault(code, []).append(record)
    if not by_code:
        return f"{experiment.name}: no finished runs, apart from trials"
    return "\n\n".join(_table(experiment, code, found) for code, found in by_code.items())


def _table(experiment: Experiment, code: str, records: Sequence[Record]) -> str:
    varied = [name for name in experiment.varied if name != "seed"]
    lines: dict[tuple[str, ...], list[Record]] = {}
    for record in records:
        lines.setdefault(tuple(_value(record.facts, name) for name in varied), []).append(record)
    header = [*varied, "test", "every seed", *REFERENCES]
    rows = [header, ["---"] * len(header)]
    for values, found in lines.items():
        scores = [record.scores["test"] for record in found]
        seeds = ", ".join(f"{record.facts['seed']}: {record.scores['test']:.1f}" for record in found)
        known = [f"{mean(record.scores[name] for record in found):.1f}" for name in REFERENCES]
        rows.append([*values, f"{mean(scores):.1f}", seeds, *known])
    title = f"{experiment.name}, {experiment.depth} depth, {len(records)} of {len(experiment.runs)} runs, code {code}"
    return "\n".join([title, "", *(f"| {' | '.join(row)} |" for row in rows)])


def _value(facts: Mapping[str, str], name: str) -> str:
    """Return a setting. One with several parts, such as a merge and its levels, is recorded as several facts."""
    return ", ".join(value for fact, value in facts.items() if fact == name or fact.startswith(f"{name}."))


def main(arguments: Sequence[str] | None = None) -> None:
    """Print the tables of one experiment."""
    parser = argparse.ArgumentParser(description="Show the recorded runs of an experiment.")
    parser.add_argument("file", type=Path, help="a file in experiments/")
    experiment = read_experiment(parser.parse_args(arguments).file)
    print(tables(experiment, MlflowTracker(Path("runs") / "runs.db").finished(experiment.name)))


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    main()
