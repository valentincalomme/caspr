import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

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


@pytest.mark.xfail
@settings(deadline=None)
@given(
    embedder=embedders(use_dropout=False),
    tokens=st.tuples(tokens(), tokens()).filter(lambda x: x[0] != x[1]),
)
def test_use_embedder(embedder: Embedder, tokens: tuple[Token, Token]) -> None:
    """Generic test for the embedder."""
    token1, token2 = tokens

    # We now define an optimizer and some targets to perform a learning pass
    opt = torch.optim.SGD(embedder.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    embedder.bind_optimizer(opt)

    # First, we'll compute some initial embeddings
    embedding1 = embedder([token1]).squeeze(0)
    embedding2 = embedder([token2]).squeeze(0)

    assert tuple(embedding1.shape) == (embedder.out_dim,)
    assert tuple(embedding2.shape) == (embedder.out_dim,)

    target1, target2 = (torch.rand(embedder.out_dim), torch.rand(embedder.out_dim))

    initial_loss = loss_fn(embedding1, target1) + loss_fn(embedding2, target2)

    # And perform an optimization step

    opt.zero_grad()
    loss = loss_fn(embedder([token1]).squeeze(0), target1) + loss_fn(
        embedder([token2]).squeeze(0), target2
    )
    loss.backward()
    opt.step()

    # Now we need to check that the embedder returns different embeddings because it
    # learned
    trained_embedding1 = embedder([token1]).squeeze(0)
    trained_embedding2 = embedder([token2]).squeeze(0)

    assert not torch.equal(
        embedding1.detach().clone(), trained_embedding1.detach().clone()
    )
    assert not torch.equal(
        embedding2.detach().clone(), trained_embedding2.detach().clone()
    )

    # And since they have different targets, they should have learned in different ways
    assert not torch.equal(trained_embedding1, trained_embedding2)

    final_loss = loss_fn(trained_embedding1, target1) + loss_fn(
        trained_embedding2, target2
    )
    assert not torch.isnan(final_loss)

    # And we make sure that the model actually learned in the right direction
    assert float(final_loss.detach()) < float(initial_loss.detach())
