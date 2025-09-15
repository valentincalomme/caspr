from datetime import datetime, timedelta

from ._base import CASPrBaseModel


class ExperimentConfig(CASPrBaseModel):
    """Configuration used to define an experiment's run."""


class RunData(CASPrBaseModel):
    """Data gathered during the run of the experiment."""

    start: datetime
    duration: timedelta

    @property
    def end(self) -> datetime:
        """End time of the experiment."""
        return self.start + self.duration
