"""Keeps records of runs. This one keeps them in memory, for tests.

Spec: specs/tracking/tracker.md
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True, kw_only=True)
class Record:
    """A finished run."""

    run: str
    facts: Mapping[str, str]
    scores: Mapping[str, float]


class RunLog(Protocol):
    """Writes about one run."""

    def score(self, name: str, value: float, *, number: int = 0) -> None:
        """Write a score, with the number of the round if it belongs to one."""

    def finish(self, facts: Mapping[str, str]) -> None:
        """Add what is only known at the end, and close the record."""


class Tracker(Protocol):
    """Keeps the records of all experiments."""

    def start(self, experiment: str, run: str, facts: Mapping[str, str]) -> RunLog:
        """Open a record, or go on with the open one of this run."""

    def finished(self, experiment: str) -> Sequence[Record]:
        """Return the finished runs of an experiment, the oldest first."""


@dataclass
class _MemoryLog:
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

    def start(self, experiment: str, run: str, facts: Mapping[str, str]) -> RunLog:
        """Open a record, or go on with the open one of this run."""
        log = self._logs.setdefault((experiment, run), _MemoryLog(facts={}))
        log.facts = {**facts, **log.facts}
        return log

    def finished(self, experiment: str) -> Sequence[Record]:
        """Return the finished runs of an experiment, the oldest first."""
        return [
            Record(run=run, facts=dict(log.facts), scores=dict(log.scores))
            for (name, run), log in self._logs.items()
            if name == experiment and log.done
        ]
