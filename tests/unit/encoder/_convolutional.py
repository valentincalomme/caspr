import hypothesis.strategies as st
from hypothesis import given
from torch import rand

from caspr.encoder import ConvolutionalEncoder


@given(
    in_dim=st.integers(min_value=1, max_value=64),
    out_dim=st.integers(min_value=1, max_value=64),
    num_layers=st.integers(min_value=1, max_value=3),
    embedding_dims=st.tuples(
        st.integers(min_value=1, max_value=8), st.integers(min_value=1, max_value=16)
    ),
)
def test_single_pass(
    in_dim: int,
    out_dim: int,
    num_layers: int,
    embedding_dims: tuple[int, int],
) -> None:
    """Test that the encoder can process input and respect the desired dimensions."""
    encoder = ConvolutionalEncoder(
        in_dim=in_dim, out_dim=out_dim, num_layers=num_layers
    )

    batch_size, sequence_length = embedding_dims
    embeddings = rand(batch_size, sequence_length, encoder.in_dim)

    output = encoder(embeddings)

    assert tuple(output.shape) == (batch_size, sequence_length, encoder.out_dim)
