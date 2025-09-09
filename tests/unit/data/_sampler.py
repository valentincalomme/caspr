import math
from collections.abc import Mapping

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.data import Sampler


@given(
    weights=st.dictionaries(
        keys=st.text(),
        values=st.floats(
            min_value=0.0, exclude_min=True, allow_infinity=False, allow_nan=False
        ),
        min_size=1,
    ),
    seed=st.one_of(
        st.floats(allow_infinity=False, allow_nan=False),
        st.text(),
        st.binary(),
        st.binary().map(bytearray),
        st.none(),
    ),
)
def test_generic_sampler_operations(
    weights: Mapping[str, float], seed: float | str | bytes | bytearray | None
) -> None:
    """Create a sampler and test its behaviour."""
    sampler = Sampler(weights, seed=seed)

    # the items must be the weights themselves
    assert sampler.weights == weights

    # probabilities should cover the same items, be positive, and sum to 1
    probs = sampler.probabilities
    assert set(probs.keys()) == set(weights.keys())
    assert all(p >= 0 and math.isfinite(p) for p in probs.values())
    assert math.fsum(probs.values()) == pytest.approx(1.0)


@given(
    weights=st.dictionaries(keys=st.text(), values=st.floats(max_value=0.0), min_size=1)
)
def test_invalid_initialization__negative_weight(weights: Mapping[str, float]) -> None:
    """Ensure invalid initialization raises error."""
    with pytest.raises(ValueError, match="must be strictly positive"):
        Sampler(weights=weights)


@given(st.text())
def test_invalid_initialization__not_finite(item: str) -> None:
    """Ensure invalid initialization raises error."""
    with pytest.raises(ValueError, match="finite"):
        Sampler(weights={item: float("inf")})

    with pytest.raises(ValueError, match="finite"):
        Sampler(weights={item: float("nan")})


def test_invalid_initialization__empty_items() -> None:
    """Ensure invalid initialization raises error."""
    with pytest.raises(ValueError, match="must not be empty"):
        Sampler(weights={})
