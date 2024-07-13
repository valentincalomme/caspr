import sys

import pytest
from pydantic import ValidationError

from caspr.components.vocabulary import Vocabulary
from caspr.errors.vocabulary import (
    InvalidVocabularyItemError,
    MaximumSizeExceededError,
    ReindexingError,
)


class TestVocabulary:
    """Tests regarding the Vocabulary class."""

    def test_bare_init(self) -> None:
        """Ensures that a Vocabulary instance can be created without argument."""
        vocab = Vocabulary[str]()
        assert isinstance(vocab, Vocabulary)

    @pytest.mark.parametrize("maximum_size", [0, -1, -sys.maxsize])
    def test_init_with_invalid_maximum_size(self, maximum_size: int) -> None:
        """Ensure that an invalid maximum size would raise an error."""
        with pytest.raises(ValidationError):
            Vocabulary[str](maximum_size=maximum_size)

    def test_add_disallowed_item(self) -> None:
        """Ensure that adding a disallowed item raises the adequate exception."""
        # We create a vocabulary that doesn't accept any items
        vocabulary = Vocabulary[str](is_item_allowed=lambda _: False)

        with pytest.raises(InvalidVocabularyItemError):
            vocabulary.add("Hello, I am some item.")

    def test_add_maximum_size(self) -> None:
        """Adding an item once the vocabulary has reached its max size should fail."""
        vocab = Vocabulary[str](maximum_size=1)
        index = vocab.add("hello")

        with pytest.raises(MaximumSizeExceededError):
            vocab.add("world")

        # It is allowed to keep adding an existing item
        vocab.add("hello")

        # It is also allowed to keep adding it if we use its existing index
        vocab.add("hello", index=index)
        vocab.add("hello", index=vocab.get("hello"))

    def test_add_reindexed_item(self) -> None:
        """Reindexing an item is not allowed and should raise an exception."""
        vocab = Vocabulary[str]()
        index = vocab.add("hello")

        with pytest.raises(ReindexingError):
            vocab.add("hello", index=index + 1)
        index = vocab.add("hello")

        with pytest.raises(ReindexingError):
            vocab.add("hello", index=index + 1)
