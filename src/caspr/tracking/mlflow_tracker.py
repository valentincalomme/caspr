"""Keeps records of runs with MLflow, in one local file."""

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Run

from caspr.tracking.tracker import Record, RunLog, new_run_id

RUN_ID, FINGERPRINT = "caspr.run_id", "caspr.fingerprint"  # tags of a run


class _MlflowLog:
    def __init__(self, client: MlflowClient, number: str, run_id: str) -> None:
        self.run_id = run_id
        self._client = client
        self._number = number

    def score(self, name: str, value: float, *, number: int = 0) -> None:
        self._client.log_metric(self._number, name, value, step=number)

    def finish(self, facts: Mapping[str, str]) -> None:
        for name, value in facts.items():
            self._client.log_param(self._number, name, value)
        self._client.set_terminated(self._number)


class MlflowTracker:
    """Writes to a SQLite file. `mlflow ui --backend-store-uri sqlite:///<file>` shows it."""

    def __init__(self, file: Path, *, page_size: int = 1000) -> None:
        """Make the file if it isn't there yet. MLflow is asked for `page_size` runs at a time."""
        self._page_size = page_size
        for name in ("mlflow", "alembic"):
            logging.getLogger(name).setLevel(logging.WARNING)  # no announcements about making tables
        file.parent.mkdir(parents=True, exist_ok=True)
        self._files = file.parent / "files"
        self._client = MlflowClient(tracking_uri=f"sqlite:///{file.resolve()}")

    def start(self, experiment: str, fingerprint: str, facts: Mapping[str, str]) -> RunLog:
        """Open a record, or go on with the open one of this run."""
        known = self._client.get_experiment_by_name(experiment)
        number = (
            self._client.create_experiment(experiment, artifact_location=self._files.resolve().as_uri())
            if known is None
            else known.experiment_id
        )
        same = [found for found in self._runs(experiment) if found.data.tags[FINGERPRINT] == fingerprint]
        if same:
            record = same[0]
        else:
            run_id = new_run_id()
            record = self._client.create_run(number, tags={RUN_ID: run_id, FINGERPRINT: fingerprint}, run_name=run_id)
        # The first start may have been broken off before it wrote everything
        for name in facts.keys() - record.data.params.keys():
            self._client.log_param(record.info.run_id, name, facts[name])
        return _MlflowLog(self._client, record.info.run_id, record.data.tags[RUN_ID])

    def finished(self, experiment: str) -> Sequence[Record]:
        """Return the finished runs of an experiment, the oldest first."""
        return [
            Record(
                run_id=found.data.tags[RUN_ID],
                fingerprint=found.data.tags[FINGERPRINT],
                facts=dict(found.data.params),
                scores=dict(found.data.metrics),
            )
            for found in self._runs(experiment)
            if found.info.status == "FINISHED"
        ]

    def _runs(self, experiment: str) -> list[Run]:
        known = self._client.get_experiment_by_name(experiment)
        if known is None:
            return []
        runs: list[Run] = []
        page = None
        while True:
            found = self._client.search_runs(
                [known.experiment_id], max_results=self._page_size, order_by=["start_time ASC"], page_token=page
            )
            runs += [run for run in found if RUN_ID in run.data.tags]  # others were not made by us
            page = found.token
            if not page:
                return runs
