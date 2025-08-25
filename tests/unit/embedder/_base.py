import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.embedder import Embedder
from caspr.token import Token
from tests.strategies.embedder import embedders
from tests.strategies.token import tokens


@given(
    out_dim=st.integers(min_value=1, max_value=32),
    kernel_dim=st.integers(min_value=1, max_value=32),
    kwargs=st.fixed_dictionaries({
        "activation": st.sampled_from(["gelu", "relu"]),
        "feedforward_multiplier": st.integers(min_value=1, max_value=8),
        "dropout": st.floats(min_value=0.0, max_value=1.0),
    }),
)
def test_constructor(out_dim: int, kernel_dim: int, kwargs: Embedder.InitArgs) -> None:
    """Test various initialization methods."""
    embedder = Embedder(out_dim=out_dim, kernel_dim=kernel_dim, **kwargs)

    assert embedder.out_dim == out_dim
    assert embedder.kernel_dim == kernel_dim


def test_invalid_initialization() -> None:
    """Ensure invalid initialization values raise errors."""
    with pytest.raises(ValueError, match="must be strictly positive"):
        Embedder(out_dim=-1)
    with pytest.raises(ValueError, match="must be strictly positive"):
        Embedder(out_dim=0)
    with pytest.raises(ValueError, match="must be strictly positive"):
        Embedder(kernel_dim=-1)
    with pytest.raises(ValueError, match="must be strictly positive"):
        Embedder(kernel_dim=0)


@given(embedder=embedders(), token=tokens())
def test_use_embedder(embedder: Embedder, token: Token) -> None:
    """Generic test for the embedder."""
    embedding = embedder([token, token, token])

    assert tuple(embedding.shape) == (3, embedder.out_dim)
