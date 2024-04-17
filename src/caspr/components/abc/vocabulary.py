import sys
from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterator, Mapping
from typing import TypeVar

from bidict import BidirectionalMapping, MutableBidirectionalMapping, bidict
from pydantic import ConfigDict, validate_call

from caspr.types import StrictlyPositiveInteger

T = TypeVar("T", bound=Hashable)


class Vocabulary(ABC, BidirectionalMapping[T, StrictlyPositiveInteger]):
    """A vocabulary is a bidirectional mapping between hashable items and integers."""

    @validate_call(config=ConfigDict(strict=True))
    def __init__(
        self,
        *,
        maximum_size: StrictlyPositiveInteger = sys.maxsize,
        items: Mapping[T, int] = {},
    ) -> None:
        """Initializes Vocabulary with a default out-of-vocabulary token.

        Args:
            maximum_size (StrictlyPositiveInteger): Maximum size. By default, the size
                is sys.maxsize making the vocabulary, practically, infinite.
            items (Mapping[str, int]): Items to populate the vocabulary with. By
                default, the vocabulary is initialized as en empty vocabulary.
        """
        self.__maximum_size = maximum_size
        self.__data: MutableBidirectionalMapping[T, int] = bidict(items)

    def __iter__(self) -> Iterator[T]:
        return iter(self.__data)

    def __len__(self) -> int:
        return len(self.__data)

    def __getitem__(self, item: T) -> StrictlyPositiveInteger:
        return self.__data[item]

    @property
    def inverse(self) -> BidirectionalMapping[int, T]:
        """Inverse vocabulary where the keys are integers and the values are strings."""
        return self.__data.inverse

    @property
    def maximum_size(self) -> StrictlyPositiveInteger:
        """Maximum number of elements in the dictionary."""
        return self.__maximum_size

    @abstractmethod
    def add(self, item: T, index: int | None = None) -> int:
        """Adds an item to the vocabulary.

        Args:
            item (T): Item to add to the dictionary
            index (int | None, optional): Index for the item to add. If the index isn't
                provided, the method will generate one.

        Returns:
            int: The index corresponding to the newly added item.
        """
        raise NotImplementedError
