from caspr.components import abc
from errors import MaximumSizeExceededError, ReindexingError


class Vocabulary(abc.Vocabulary[str]):
    """Bidirectional mapping between strings and strictly positive integers."""

    def add(self, item: str, index: int | None = None) -> int:
        """Adds an item to the vocabulary and, optionally, explicitly sets its index.

        Adding an item already present in the vocabulary is allowed if:
        - the index provided is `None`
        - the index provided is the same as the item's index

        Args:
            item (str): Item to add to the vocabulary. Can be any string.
            index (int | None): Index to link to the item when adding it.

        Raises:
            ReindexingError: If the item already exists in the vocabulary and we attempt
                to give it a different index.
            MaximumSizeExceededError: If the vocabulary is already full and we try to
                add a new item.

        Returns:
            int: The index the item was given in the vocabulary
        """
        # if both the item and the index exist in the vocabulary
        if item in self and index in self.inverse:
            if self[item] != index:
                raise ReindexingError(item)
            # if not, we simply return its index
            return self[item]

        # if we've reached the maximum size of the vocabulary, we cannot add the item
        if len(self) == self.maximum_size:
            raise MaximumSizeExceededError(self.maximum_size)

        # we add the item to the vocabulary and its index becomes:
        self.__data[item] = index or len(self)

        return self.__data[item]
