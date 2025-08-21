from collections.abc import Iterable

from hypothesis import given
from hypothesis import strategies as st

from caspr.sampler import Sampler


@given(st.iterables(elements=st.text(), min_size=1))
def test_default_constructor(elements: Iterable[object]) -> None:
    """Test default constuctor."""
    Sampler(elements)
