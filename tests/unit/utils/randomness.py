import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.utils.randomness import seeded_vector


@given(
    keys=st.tuples(st.text(), st.text()).filter(lambda x: x[0] != x[1]),
    dim=st.integers(min_value=1, max_value=16),
)
def test_seeded_vector(keys: tuple[str, str], dim: int) -> None:
    """Test that the same seeded vector is returned per key."""
    vector_0 = seeded_vector(key=keys[0], dim=dim)
    assert tuple(vector_0.shape) == (dim,)

    vector_0_again = seeded_vector(key=keys[0], dim=dim)
    assert tuple(vector_0_again.shape) == (dim,)

    assert vector_0.equal(vector_0_again)

    vector_1 = seeded_vector(key=keys[1], dim=dim)
    assert tuple(vector_1.shape) == (dim,)

    vector_1_again = seeded_vector(key=keys[1], dim=dim)
    assert tuple(vector_1_again.shape) == (dim,)

    assert vector_1.equal(vector_1_again)

    assert not vector_0.equal(vector_1)


@given(st.integers(max_value=-1))
def test_invalid_dimension(invalid: int) -> None:
    """Ensure an invalid dimension raises an error."""
    with pytest.raises(ValueError, match="must be strictly positive"):
        seeded_vector("some key", dim=invalid)
