from typing import Required, TypedDict


class Metric(TypedDict, total=False):
    """Metric as defined by MLFlow."""

    key: Required[str]
    value: Required[float]
    step: int
    synchronous: bool
    timestamp: int
    run_id: str
    model_id: str
