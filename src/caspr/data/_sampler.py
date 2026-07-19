from __future__ import annotations

import math
from collections.abc import Hashable
from typing import TYPE_CHECKING, Self

from caspr.utils.mixins import RandomMixin

if TYPE_CHECKING:
    from collections.abc import Mapping


class Sampler[T: Hashable = str](RandomMixin):
    """A sampler object can return objects given particular sampling items."""

    __slots__ = ("__weights",)

    def __init__(
        self,
        weights: Mapping[T, float],
        *,
        seed: float | str | bytes | bytearray | None = None,
    ) -> None:
        super().__init__(seed=seed)

        self.validate_weights(weights)

        self.__weights = dict(weights)

    def update(self, weights: Mapping[T, float]) -> Self:
        """Update the weights of existing items or add new ones."""
        self.validate_weights(weights)
        self.__weights.update(weights)
        return self

    @property
    def weights(self) -> Mapping[T, float]:
        """Each item's weight."""
        return self.__weights

    @property
    def probabilities(self) -> Mapping[T, float]:
        """Each item's normalized probability."""
        maximum = max(self.__weights.values())

        if math.isclose(maximum, 0.0):
            return {item: 1.0 / len(self.weights) for item in self.weights}

        scaled = {item: value / maximum for item, value in self.__weights.items()}
        total = math.fsum(scaled.values())
        return {item: weight / total for item, weight in scaled.items()}

    def sample(self) -> T:
        """Samples an item."""
        return self.random_generator.choices(
            list(self.probabilities.keys()),
            list(self.probabilities.values()),
            k=1,
        )[0]

    @staticmethod
    def validate_weights(weights: Mapping[T, float]) -> None:
        if len(weights) == 0:
            msg = "Invalid items: must not be empty"
            raise ValueError(msg)

        if any(weight < 0 or not math.isfinite(weight) for weight in weights.values()):
            msg = "Invalid weights: each weight must be positive and finite."
            raise ValueError(msg)
