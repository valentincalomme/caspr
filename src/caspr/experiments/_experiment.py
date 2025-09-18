from __future__ import annotations

import traceback as traceback_module
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Self, TypedDict, Unpack, final

import mlflow

from caspr.utils.regex import camel_to_snake

from ._utils import DEFAULT_URI

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import TracebackType


class Config(TypedDict, total=False):
    run_name: str
    tracking_uri: str
    name: str
    tags: Mapping[str, object]


class Experiment(ABC):
    """Object containing code used to run an experiment."""

    __slots__ = (
        "__name",
        "__run_name",
        "__tags",
        "__tracking_uri",
    )

    def __init__(self, **config: Unpack[Config]) -> None:
        self.__run_name = config.get("run_name")
        self.__tracking_uri = config.get("tracking_uri", DEFAULT_URI)
        self.__name = config.get("name", camel_to_snake(type(self).__name__))
        self.__tags = dict(config.get("tags", {}))

    def __enter__(self) -> Self:
        """Sets up an MLFlow experiment."""
        mlflow.set_tracking_uri(self.__tracking_uri)
        mlflow.set_experiment(self.__name)
        mlflow.start_run(run_name=self.__run_name)

        if self.__tags is not None:
            mlflow.set_tags(self.__tags)

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Gracefully handles failure, should it occur, otherwise end the run."""
        if exc_type is not None:
            mlflow.set_tag("error_type", exc_type.__name__)
            if exc_value is not None:
                mlflow.set_tag("error_msg", str(exc_value))
                if traceback is not None:
                    mlflow.log_text(
                        "".join(
                            traceback_module.format_exception(
                                exc_type, exc_value, traceback
                            )
                        ),
                        "traceback.txt",
                    )

            if exc_type is KeyboardInterrupt:
                mlflow.end_run("KILLED")
            else:
                mlflow.end_run("FAILED")
        else:
            mlflow.end_run("FINISHED")

    @abstractmethod
    def run(self) -> None:
        """Defines what needs to happen within the experiment."""
        return

    @final
    def run_experiment(self, name: str | None = None) -> None:
        """Launches a run of the experiment under a specific name."""
        previous = self.__run_name
        self.__run_name = name if name is not None else self.__run_name
        try:
            with self as experiment:
                experiment.run()
        finally:
            self.__run_name = previous
