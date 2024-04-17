import pytest

from caspr.components import Vocabulary
from errors import MaximumSizeExceededError


class TestVocabulary:
    """Tests regarding the Vocabulary class."""

    def test_bare_init(self) -> None:
        """Ensures that a Vocabulary instance can be created without argument."""
        vocab = Vocabulary()
        assert isinstance(vocab, Vocabulary)

    def test_add_maximum_size(self) -> None:
        """Adding an item once the vocabulary has reached its max size shoudl fail."""
        vocab = Vocabulary(maximum_size=1)
        vocab.add("hello")

        with pytest.raises(MaximumSizeExceededError):
            vocab.add("world")
