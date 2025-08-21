import random
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from typing import Annotated, Self, TypeVar, override

from pydantic import BeforeValidator, Field, validate_call

T = TypeVar("T", bound=Hashable)


class Sampler(Iterator[T]):
    """A sampler object can return objects given particular sampling weights."""

    __slots__ = ("__rnd", "__weights")

    @validate_call
    def __init__(
        self,
        items: Annotated[Iterable[T], Field(min_length=1), BeforeValidator(set)],
        *,
        seed: float | str | None = None,
    ) -> None:
        self.seed(seed)
        self.__weights: dict[T, float] = {
            item: self.random_generator.random() for item in items
        }

    def __getitem__(self, key: T) -> float:
        return self.__weights[key]

    def __setitem__(self, key: T, value: float) -> None:
        self.__weights[key] = value

    @override
    def __next__(self) -> T:
        return self.random_generator.choices(
            list(self.__weights.keys()),
            list(self.__weights.values()),
            k=1,
        )[0]

    @override
    def __iter__(self) -> Self:
        return self

    @property
    def weights(self) -> Mapping[T, float]:
        """Returns the items and their raw weights."""
        return self.__weights

    @property
    def probabilities(self) -> Mapping[T, float]:
        """Returns the items their normalized probability to be sampled."""
        total = sum(self.__weights.values())
        return {item: weight / total for item, weight in self.weights.items()}

    @property
    def random_generator(self) -> random.Random:
        """Random generator used by the sampler."""
        return self.__rnd

    def sample(self) -> T:
        """Samples an item."""
        return next(self)

    def batch(self, n: int) -> Sequence[T]:
        """Samples of a batch of `n` items. Duplicates may be returned."""
        return [next(self) for _ in range(n)]

    def seed(self, seed: float | str | None = None) -> None:
        """Set, or reset, the seed for this sampler."""
        self.__rnd = random.Random(seed)
