import traceback
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import ClassVar, Self, final, override

from caspr.data.models import ExperimentConfig, RunData
from caspr.utils.regex import camel_to_snake


class Experiment[C: ExperimentConfig = ExperimentConfig](ABC):
    """Object used to define experiments."""

    __slots__ = ("__config", "__directory", "__results_dir", "__start")
    base_dir: ClassVar[Path] = Path("data/experiments")

    def __init__(self, config: C, *, directory: Path | None = None) -> None:
        self.__config = config
        self.__directory = directory
        self.__results_dir: Path | None = None
        self.__start: datetime | None = None

    @property
    def config(self) -> C:
        """The experiment's configuration."""
        return self.__config

    @property
    def data_dir(self) -> Path:
        """Path to use when storing experiment results."""
        return self.base_dir / str(self).lstrip("/")

    @property
    def results_dir(self) -> Path:
        """The directory where the experiment's results are stored."""
        if self.__results_dir is None:
            self.__results_dir = self.data_dir / self.start.strftime(
                "%Y-%m-%d_%H-%M-%S"
            )
        return self.__results_dir

    @property
    def start(self) -> datetime:
        """The time at which the experiment started."""
        if self.__start is None:
            self.__start = datetime.now(UTC)
        return self.__start

    @override
    def __repr__(self) -> str:
        full_name = camel_to_snake(type(self).__name__)
        if self.__directory is not None:
            full_name = str(
                Path(full_name)
                / self.__directory.relative_to(self.__directory.anchor or ".")
            )
        return camel_to_snake(full_name)

    def __enter__(self) -> Self:
        """Initialize the directories linked to that experiment."""
        self.results_dir.mkdir()

        with (self.results_dir / "config.json").open("w", encoding="utf-8") as file:
            file.write(self.config.model_dump_json())

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """Validates the results and stores the exception if needed."""
        if not self.results_dir.exists():
            msg = "results_dir is not set or doesn't exist."
            raise ValueError(msg)

        if self.__start is None:
            msg = "self.__start may not be None"
            raise ValueError(msg)

        with (self.results_dir / "errors.log").open("a", encoding="utf-8") as file:
            traceback.print_exception(exc_type, exc_value, _traceback, file=file)

        with (self.results_dir / "run_data.json").open("w", encoding="utf-8") as file:
            file.write(
                RunData(
                    start=self.start, duration=datetime.now(UTC) - self.start
                ).model_dump_json()
            )

    @final
    def run_experiment(self) -> None:
        """Running the experiment with a clean setup and teardown."""
        with self as experiment:
            experiment.run()

    @abstractmethod
    def run(self) -> None:
        """Defines what the experiment will do."""
