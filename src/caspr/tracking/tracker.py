"""Keeps records of runs. This one keeps them in memory, for tests."""

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True, kw_only=True)
class Record:
    """A finished run. Runs with the same fingerprint have the same settings, code and data."""

    run_id: str
    fingerprint: str
    facts: Mapping[str, str]
    scores: Mapping[str, float]


class RunLog(Protocol):
    """Writes about one run."""

    @property
    def run_id(self) -> str:
        """The ID that the run got when it first started. Sorted by ID, the oldest run comes first."""

    def score(self, name: str, value: float, *, number: int = 0) -> None:
        """Write a score, with the number of the round if it belongs to one."""

    def finish(self, facts: Mapping[str, str]) -> None:
        """Add what is only known at the end, and close the record."""


class Tracker(Protocol):
    """Keeps the records of all experiments."""

    def start(self, experiment: str, fingerprint: str, facts: Mapping[str, str]) -> RunLog:
        """Open a record, or go on with the open one of this run."""

    def finished(self, experiment: str) -> Sequence[Record]:
        """Return the finished runs of an experiment, the oldest first."""


def new_run_id() -> str:
    """Make an ID that starts with the time."""
    return str(uuid.uuid7())


@dataclass
class _MemoryLog:
    run_id: str
    facts: dict[str, str]
    scores: dict[str, float] = field(default_factory=dict)
    done: bool = False

    def score(self, name: str, value: float, *, number: int = 0) -> None:  # noqa: ARG002, only the last one is kept
        self.scores[name] = value

    def finish(self, facts: Mapping[str, str]) -> None:
        self.facts.update(facts)
        self.done = True


class MemoryTracker:
    """Forgets everything when the program ends."""

    def __init__(self) -> None:
        """Start without records."""
        self._logs: dict[tuple[str, str], _MemoryLog] = {}

    def start(self, experiment: str, fingerprint: str, facts: Mapping[str, str]) -> RunLog:
        """Open a record, or go on with the open one of this run."""
        log = self._logs.setdefault((experiment, fingerprint), _MemoryLog(run_id=new_run_id(), facts={}))
        log.facts = {**facts, **log.facts}
        return log

    def finished(self, experiment: str) -> Sequence[Record]:
        """Return the finished runs of an experiment, the oldest first."""
        return [
            Record(run_id=log.run_id, fingerprint=fingerprint, facts=dict(log.facts), scores=dict(log.scores))
            for (name, fingerprint), log in self._logs.items()
            if name == experiment and log.done
        ]
