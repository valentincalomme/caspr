from __future__ import annotations

from typing import TYPE_CHECKING

import hypothesis.strategies as st
import pytest
from hypothesis import given

from caspr.encoder import (
    ConvolutionalEncoder,
    RecurrentEncoder,
    TransformerEncoder,
)

if TYPE_CHECKING:
    from caspr.encoder import (
        Encoder,
    )


@given(
    in_dim=st.integers(min_value=1, max_value=64),
    out_dim=st.integers(min_value=1, max_value=64),
    num_layers=st.integers(min_value=1, max_value=3),
    encoder_type=st.sampled_from([
        ConvolutionalEncoder,
        RecurrentEncoder,
        TransformerEncoder,
    ]),
)
def test_initialization(
    encoder_type: type[Encoder], in_dim: int, out_dim: int, num_layers: int
) -> None:
    """Test that initialization doesn't modify the values."""
    encoder = encoder_type(in_dim=in_dim, out_dim=out_dim, num_layers=num_layers)

    assert encoder.in_dim == in_dim
    assert encoder.out_dim == out_dim
    assert encoder.num_layers == num_layers

    assert encoder.encoder is not None


@given(
    values=st.tuples(st.integers(), st.integers(), st.integers()).filter(
        lambda x: any(v < 1 for v in x)  # at least one value must be invalid
    ),
    encoder_type=st.sampled_from([
        ConvolutionalEncoder,
        RecurrentEncoder,
        TransformerEncoder,
    ]),
)
def test_invalid_initialization(
    encoder_type: type[Encoder], values: tuple[int, int, int]
) -> None:
    in_dim, out_dim, num_layers = values
    with pytest.raises(ValueError, match="must be strictly positive"):
        encoder_type(in_dim=in_dim, out_dim=out_dim, num_layers=num_layers)
