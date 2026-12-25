"""Rules that end training, each with its own reason.

Spec: specs/training/stopping.md
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

type StopReason = Literal["nothing left to learn", "examples", "compute", "hours", "rounds"]


@dataclass(frozen=True, kw_only=True)
class Progress:
    """How far training is."""

    steps: int = 0
    examples: int = 0
    characters: int = 0
    hours: float = 0.0
    loss_left: bool = True


class StopRule(Protocol):
    """Looks at the progress after every step and every round."""

    def check(self, progress: Progress, /) -> StopReason | None:
        """Return the reason to stop, or None to go on."""


class NothingLeftToLearn:
    """No training example gives any loss."""

    def check(self, progress: Progress, /) -> StopReason | None:
        """Trust the check that is done after every round."""
        return None if progress.loss_left else "nothing left to learn"


@dataclass(frozen=True, kw_only=True)
class MaxExamples:
    """Enough examples were used, counting repeats."""

    limit: int

    def check(self, progress: Progress, /) -> StopReason | None:
        """Count examples."""
        return "examples" if progress.examples >= self.limit else None


@dataclass(frozen=True, kw_only=True)
class MaxCompute:
    """Enough characters were read, counting repeats."""

    characters: int

    def check(self, progress: Progress, /) -> StopReason | None:
        """Count characters."""
        return "compute" if progress.characters >= self.characters else None


@dataclass(frozen=True, kw_only=True)
class MaxHours:
    """It took long enough. Differs per machine, so not for runs that are compared."""

    hours: float

    def check(self, progress: Progress, /) -> StopReason | None:
        """Look at the clock."""
        return "hours" if progress.hours >= self.hours else None


def first_reason(rules: Sequence[StopRule], progress: Progress) -> StopReason | None:
    """Return the reason of the first rule that applies."""
    return next((reason for rule in rules if (reason := rule.check(progress))), None)
