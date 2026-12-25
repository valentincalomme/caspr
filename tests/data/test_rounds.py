"""Tests of dividing examples over batches."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.data.rounds import RoundsByLength


@pytest.mark.spec("ROUNDS-1")
@given(lengths=st.lists(st.integers(1, 50), max_size=100), size=st.integers(1, 9), number=st.integers(0, 99))
def test_every_example_is_used_once(lengths: list[int], size: int, number: int) -> None:
    """Nothing is skipped or repeated, also if the last batch is not full."""
    rounds = RoundsByLength(lengths, batch_size=size, seed=0)
    batches = rounds.plan(number)
    assert len(batches) == rounds.steps
    for given_batches in (batches, rounds.everything()):
        assert sorted(position for batch in given_batches for position in batch) == list(range(len(lengths)))
    assert all(0 < len(batch) <= size for batch in batches)


@pytest.mark.spec("ROUNDS-2", "ROUNDS-3")
def test_a_round_depends_on_seed_and_number_only() -> None:
    """So a run can go on from round 3 without doing the first two again."""
    lengths = [5] * 40
    used, fresh = (RoundsByLength(lengths, batch_size=4, seed=1) for _ in range(2))
    assert used.plan(1) != used.plan(2)
    assert used.plan(3) == fresh.plan(3)
    assert fresh.plan(3) != RoundsByLength(lengths, batch_size=4, seed=2).plan(3)


@pytest.mark.spec("ROUNDS-4")
def test_batches_hold_similar_lengths() -> None:
    """With 20 batches of 5, sorting them together puts equal lengths in one batch."""
    batches = RoundsByLength([position % 20 for position in range(100)], batch_size=5, seed=0).plan(0)
    assert all(len({position % 20 for position in batch}) == 1 for batch in batches)
