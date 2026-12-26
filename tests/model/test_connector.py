"""Tests of going from the size of the features to that of the model, and back."""

import pytest
import torch

from caspr.model.connector import Connector, Projector


@pytest.mark.spec("CONNECT-1", "CONNECT-3")
@pytest.mark.parametrize("model", [8, 16, 32])
def test_every_size_fits_every_other(model: int) -> None:
    """There is a layer with weights in both directions, also between equal sizes."""
    connector, projector = Connector(features=16, model=model), Projector(model=model, features=16)
    vectors = torch.randn(2, 3, 16)
    inside = connector(vectors)
    assert inside.shape == (2, 3, model)
    assert not torch.equal(inside[..., :8], vectors[..., :8])
    assert projector(inside).shape == (2, 3, 16)


@pytest.mark.spec("CONNECT-5")
def test_a_projection_stays_in_the_range_of_the_candidates() -> None:
    """However large the weights become."""
    projector = Projector(model=8, features=16)
    for weights in projector.dense.parameters():
        weights.data *= 100
    assert projector(torch.randn(50, 8)).abs().max() <= 1


@pytest.mark.spec("CONNECT-6")
def test_the_limit_can_be_left_out() -> None:
    """The limited projection is the tanh of the other one."""
    limited, free = Projector(model=8, features=16), Projector(model=8, features=16, limited=False)
    free.load_state_dict(limited.state_dict())
    vectors = torch.randn(5, 8)
    torch.testing.assert_close(limited(vectors), free(vectors).tanh())
