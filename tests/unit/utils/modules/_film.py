import hypothesis.strategies as st
from hypothesis import given
from torch import rand

from caspr.utils.modules import FiLM


@given(
    in_dim=st.integers(min_value=1, max_value=16),
    feature_dim=st.integers(min_value=1, max_value=16),
    use_tanh_gamma=st.booleans(),
    initial_gamma=st.floats(min_value=-1.0, max_value=1.0),
    initial_beta=st.floats(min_value=-1.0, max_value=1.0),
)
def test_film(
    *,
    in_dim: int,
    feature_dim: int,
    use_tanh_gamma: bool,
    initial_gamma: float,
    initial_beta: float,
) -> None:
    film = FiLM(
        in_dim=in_dim,
        feature_dim=feature_dim,
        use_tanh_gamma=use_tanh_gamma,
        initial_gamma=initial_gamma,
        initial_beta=initial_beta,
    )

    assert film.out_dim == in_dim
    assert film.in_dim == in_dim

    output = film(rand(in_dim), rand(feature_dim))

    assert tuple(output.shape) == (film.out_dim,)
