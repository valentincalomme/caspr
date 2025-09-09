import math
from collections.abc import Hashable, Mapping, Sequence
from typing import Self

from caspr.utils.mixins import RandomMixin


class Sampler[T: Hashable = str](RandomMixin):
    """A sampler object can return objects given particular sampling items."""

    __slots__ = ("__initial_random_state", "__rnd", "__weights")

    def __init__(
        self,
        weights: Mapping[T, float],
        *,
        seed: float | str | bytes | bytearray | None = None,
    ) -> None:
        super().__init__(seed=seed)

        self.validate_weights(weights)

        self.__weights = dict(weights)

    def __next__(self) -> T:
        return self.random_generator.choices(
            list(self.__weights.keys()),
            list(self.__weights.values()),
            k=1,
        )[0]

    def __iter__(self) -> Self:
        return self

    def update(self, weights: Mapping[T, float]) -> Self:
        """Update the weights of existing items or add new ones."""
        self.validate_weights(weights)
        self.__weights.update(weights)
        return self

    @property
    def weights(self) -> Mapping[T, float]:
        """Returns the items and their raw items."""
        return self.__weights

    @property
    def probabilities(self) -> Mapping[T, float]:
        """Returns the items their normalized probability to be sampled."""
        maximum = max(self.__weights.values())
        scaled = {item: value / maximum for item, value in self.__weights.items()}
        total = math.fsum(scaled.values())
        return {item: weight / total for item, weight in scaled.items()}

    def sample(self) -> T:
        """Samples an item."""
        return next(self)

    def batch(self, n: int) -> Sequence[T]:
        """Samples of a batch of `n` items. Duplicates may be returned."""
        return [next(self) for _ in range(n)]

    @staticmethod
    def validate_weights(weights: Mapping[T, float]) -> None:
        if len(weights) == 0:
            msg = "Invalid items: must not be empty"
            raise ValueError(msg)

        if any(weight <= 0 or not math.isfinite(weight) for weight in weights.values()):
            msg = "Invalid weights: each weight must be strictly positive and finite."
            raise ValueError(msg)
