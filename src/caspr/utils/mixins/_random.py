import random
from typing import Self


class RandomMixin:
    __slots__ = ("__initial_random_state", "__rnd")

    def __init__(self, *, seed: float | str | bytes | bytearray | None = None) -> None:
        self.__rnd = random.Random(seed)
        self.__initial_random_state = self.__rnd.getstate()

    def reset(self) -> Self:
        """Resets the tokenizer's random state to its original seed."""
        self.__rnd.setstate(self.__initial_random_state)
        return self

    def set_seed(self, seed: float | str | bytes | bytearray | None = None) -> Self:
        """Sets the seed of the internal random generator."""
        self.__rnd = random.Random(seed)
        return self

    @property
    def random_generator(self) -> random.Random:
        """Exposes the internal random generator."""
        return self.__rnd
