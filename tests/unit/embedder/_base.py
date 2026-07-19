from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn, no_grad, optim, rand, use_deterministic_algorithms

from caspr.embedder import Embedder
from tests.strategies.embedder import embedders
from tests.strategies.token import tokens

if TYPE_CHECKING:
    from caspr import Token


@given(
    out_dim=st.integers(min_value=1, max_value=32),
    kernel_dim=st.integers(min_value=1, max_value=32),
    kwargs=st.fixed_dictionaries({
        "activation": st.sampled_from(["gelu", "relu"]),
        "feedforward_multiplier": st.integers(min_value=1, max_value=8),
        "dropout": st.floats(min_value=0.0, max_value=1.0),
    }),
)
def test_constructor(
    out_dim: int, kernel_dim: int, kwargs: Embedder.TransformerArgs
) -> None:
    """Test various initialization methods."""
    embedder = Embedder(out_dim=out_dim, kernel_dim=kernel_dim, **kwargs)

    assert embedder.dimensions.output == out_dim
    assert embedder.dimensions.kernel == kernel_dim


@given(dim=st.integers(min_value=0))
def test_invalid_initialization_kernel_dim(dim: int) -> None:
    """Ensure invalid initialization values raise errors."""
    with pytest.raises(ValueError, match="must be strictly positive"):
        Embedder(kernel_dim=-dim)


@given(dim=st.integers(min_value=0))
def test_invalid_initialization_decoder_dim(dim: int) -> None:
    """Ensure invalid initialization values raise errors."""
    with pytest.raises(ValueError, match="must be strictly positive"):
        Embedder(decoder_dim=-dim)


@given(dim=st.integers(min_value=0))
def test_invalid_initialization_output_dim(dim: int) -> None:
    """Ensure invalid initialization values raise errors."""
    with pytest.raises(ValueError, match="must be strictly positive"):
        Embedder(out_dim=-dim)


@settings(deadline=None)
@given(embedder=embedders())
def test_bind_optimizer(embedder: Embedder) -> None:
    """Ensure that bind optimizer tracks all parameters including new ones."""
    embedder_parameters = set(embedder.parameters())

    opt = optim.SGD(embedder_parameters)

    opt_parameters = {
        parameter for group in opt.param_groups for parameter in group["params"]
    }

    assert all(param in opt_parameters for param in embedder_parameters)

    embedder.bank.add("Some new table")
    embedder.bind_optimizer(opt)

    new_opt_parameters = {
        parameter for group in opt.param_groups for parameter in group["params"]
    }

    new_embedder_parameters = set(embedder.parameters())

    assert len(new_opt_parameters) > len(opt_parameters)
    assert len(new_embedder_parameters) > len(embedder_parameters)

    assert all(param in new_opt_parameters for param in new_embedder_parameters)

    # and now we add another table
    embedder.bank.add("Some other table")

    even_newer_opt_parameters = {
        parameter for group in opt.param_groups for parameter in group["params"]
    }
    even_newer_embedder_parameters = set(embedder.parameters())
    assert len(even_newer_opt_parameters) > len(new_opt_parameters)
    assert len(even_newer_embedder_parameters) > len(new_embedder_parameters)

    assert all(
        param in even_newer_opt_parameters for param in even_newer_embedder_parameters
    )


@settings(deadline=None, max_examples=1)
@given(embedder=embedders(), token=tokens())
def test_use_embedder(token: Token, embedder: Embedder) -> None:
    """Generic test for the embedder."""
    use_deterministic_algorithms(mode=True, warn_only=False)

    # We now define an optimizer and some targets to perform a learning pass
    opt = optim.SGD(embedder.parameters())
    loss_fn = nn.MSELoss()

    # we define a random target and perform an optimization step
    target = rand(embedder.dimensions.output)

    embedder.bind_optimizer(opt)

    embedder.eval()
    with no_grad():
        embedding = embedder([token]).squeeze(0)
        initial_loss = float(loss_fn(embedding, target).detach())

    assert tuple(embedding.shape) == (embedder.dimensions.output,)

    embedder.train(mode=False)

    opt.zero_grad()
    embedding = embedder([token]).squeeze(0)
    loss = loss_fn(embedding, target)
    loss.backward()
    opt.step()

    # Now we check that the embedding is now different
    trained_embedding = embedder([token]).squeeze(0)

    assert not embedding.equal(trained_embedding)

    final_loss = float(loss_fn(trained_embedding, target).detach())

    # And we make sure that the model actually learned in the right direction
    assert final_loss < initial_loss
