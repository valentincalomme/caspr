from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, final, override

from caspr.data.models import ExperimentConfig, RunData
from caspr.utils.regex import camel_to_snake


class Experiment[C: ExperimentConfig = ExperimentConfig](ABC):
    """Object used to define experiments."""

    __slots__ = ("__config", "__directory")
    base_dir: ClassVar[Path] = Path("data/experiments")

    def __init__(self, config: C, *, directory: Path | None = None) -> None:
        self.__config = config
        self.__directory = directory

    @property
    def config(self) -> C:
        """The experiment's configuration."""
        return self.__config

    @property
    def data_dir(self) -> Path:
        """Path to use when storing experiment results."""
        return self.base_dir / str(self).lstrip("/")

    @override
    def __repr__(self) -> str:
        full_name = camel_to_snake(type(self).__name__)
        if self.__directory is not None:
            full_name = str(
                Path(full_name)
                / self.__directory.relative_to(self.__directory.anchor or ".")
            )
        return camel_to_snake(full_name)

    @final
    def run(self, *, allow_rerun: bool = False) -> Path:
        """Method used to start the experiment."""
        # initialize the folder where results are going to be stored
        start_time = datetime.now(UTC)

        result_dir = self.data_dir / start_time.strftime("%Y-%m-%d_%H-%M-%S")

        if not allow_rerun:
            return result_dir

        result_dir.mkdir()

        with (result_dir / "config.json").open("w", encoding="utf-8") as file:
            file.write(self.config.model_dump_json())

        try:
            # Actually run the experiments
            self.run_experiment()
        except Exception as exc:  # noqa: BLE001
            with (result_dir / "errors.log").open("a", encoding="utf-8") as file:
                file.write(f"{type(exc).__name__}: {exc}\n")
        finally:
            with (result_dir / "run_data.json").open("w", encoding="utf-8") as file:
                file.write(
                    RunData(
                        start=start_time, duration=datetime.now(UTC) - start_time
                    ).model_dump_json()
                )

        return result_dir

    @abstractmethod
    def run_experiment(self) -> None:
        """Defines what the experiment will do."""
