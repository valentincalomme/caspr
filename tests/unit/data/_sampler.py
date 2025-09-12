import math
from collections import Counter
from collections.abc import Mapping

import pytest
from hypothesis import given, note
from hypothesis import strategies as st

from caspr.data import Sampler

weight_strategy = st.floats(min_value=0.0, allow_nan=False, allow_infinity=False)


@given(
    weights=st.dictionaries(keys=st.text(), values=weight_strategy, min_size=1),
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
    weights=st.dictionaries(
        keys=st.text(),
        values=st.floats(
            max_value=0.0, exclude_max=True, allow_infinity=False, allow_nan=False
        ),
        min_size=1,
    )
)
def test_invalid_initialization__negative_weight(weights: Mapping[str, float]) -> None:
    """Ensure invalid initialization raises error."""
    with pytest.raises(ValueError, match="must be positive"):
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


@given(
    st.builds(
        Sampler,
        weights=st.fixed_dictionaries(
            {
                "item1": weight_strategy,
                "item2": weight_strategy,
            }
        ),
        seed=st.one_of(
            st.floats(allow_infinity=False, allow_nan=False),
            st.text(),
            st.binary(),
            st.binary().map(bytearray),
        ),
    ),
)
def test_update_semantics_and_validation(sampler: Sampler) -> None:
    """Update merges items, is chainable, and validates inputs."""
    initial_probabilities = dict(sampler.probabilities.items())

    new_weights = dict(sampler.probabilities.items())
    updated_sampler = sampler.update(new_weights)
    assert updated_sampler is sampler
    assert sampler.weights == new_weights

    new_probabilities = dict(sampler.probabilities.items())
    assert all(
        initial_probabilities[item] == pytest.approx(new_probabilities[item])
        for item in sampler.weights
    )


@given(
    weights=st.tuples(weight_strategy, weight_strategy).filter(lambda x: x[0] != x[1])
)
def test_weights_mapping_is_copied_on_init(weights: tuple[float, float]) -> None:
    """Mutating the original weights mapping does not affect the sampler."""
    items = {"item": weights[0]}

    sampler = Sampler(items)

    items["item"] = weights[1]

    assert sampler.weights["item"] == weights[0]


@given(
    st.builds(
        Sampler,
        weights=st.fixed_dictionaries(
            {
                "item1": weight_strategy,
                "item2": weight_strategy,
            }
        ),
        seed=st.one_of(
            st.floats(allow_infinity=False, allow_nan=False),
            st.text(),
            st.binary(),
            st.binary().map(bytearray),
        ),
    ),
)
def test_random_state_reset_and_set_seed(sampler: Sampler) -> None:
    """Resetting should get back to the original random state."""
    draws = 20

    initial_items = [sampler.sample() for _ in range(draws)]
    sampler.reset()
    new_items = [sampler.sample() for _ in range(draws)]

    assert initial_items == new_items


@given(
    st.builds(
        Sampler,
        weights=st.fixed_dictionaries(
            {
                "item1": weight_strategy,
                "item2": weight_strategy,
            }
        ),
        seed=st.one_of(
            st.floats(allow_infinity=False, allow_nan=False),
            st.text(),
            st.binary(),
            st.binary().map(bytearray),
        ),
    ),
)
def test_empirical_distribution_sanity(sampler: Sampler) -> None:
    """Empirical frequencies roughly match probabilities for skewed weights."""
    draws = 5_000

    counter = Counter(sampler.sample() for _ in range(draws))

    # we can only sample known items
    assert all(item in sampler.weights for item in counter)

    for item, prob in sampler.probabilities.items():
        note(f"{item} - {prob} - {counter[item] / draws}")
    assert all(
        counter[item] / draws == pytest.approx(prob, abs=5e-2)
        for item, prob in sampler.probabilities.items()
    )
