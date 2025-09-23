import hypothesis.strategies as st
from hypothesis import given, settings

from caspr.utils.randomness import ShuffledCycle


@settings(deadline=None)
@given(n=st.integers(min_value=2), seed=st.integers())
def test_shuffled_cycle(n: int, seed: int) -> None:
    draws = 1000

    cycle = ShuffledCycle(n=n, seed=seed)
    iterator = cycle.stream()

    # n should remain unchanged and the counters should be zero
    assert cycle.n == n
    assert cycle.epoch == 0
    assert cycle.items_seen_in_epoch == 0

    seen: set[int] = set()
    idx = 0
    while idx < draws:
        item = next(iterator)
        idx += 1

        # All items must be within the defined range
        assert 0 <= item < n, f"Out-of-range {item=}, must be within [0, n)"

        # We check that the counters are tracking epochs correctly
        assert cycle.epoch == idx // n
        # Within the same epoch, an item may only be seen once
        assert item not in seen
        # We then check we've indeed seen the right number of items
        seen.add(item)
        assert len(seen) % n == cycle.items_seen_in_epoch

        assert idx == cycle.epoch * n + cycle.items_seen_in_epoch

        if idx % n == 0:
            seen = set()
