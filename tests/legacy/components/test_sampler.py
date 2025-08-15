from collections import Counter

from caspr.components import Sampler


def test_sanity() -> None:
    """Sanity check regarding Sampler class."""
    heads_or_tails = Sampler[str](["head", "tail"])
    who_won = Counter(next(heads_or_tails) for _ in range(10000))
    assert who_won
    assert heads_or_tails is not None
