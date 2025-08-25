from collections.abc import Iterable

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from caspr.embedder import EmbeddingTable


@given(
    dim=st.integers(min_value=1, max_value=32),
    max_size=st.none() | st.integers(min_value=1),
)
def test_init_embedding_table(dim: int, max_size: int | None) -> None:
    """Ensure initialization works with valid values and raises with invalid ones."""
    table = EmbeddingTable(dim=dim, max_size=max_size)

    assert table.out_dim == dim
    assert table.max_size == max_size

    with pytest.raises(ValueError, match="must be strictly positive"):
        EmbeddingTable(dim=0)

    with pytest.raises(ValueError, match="must be strictly positive"):
        EmbeddingTable(dim=-1)

    with pytest.raises(ValueError, match="must be strictly positive"):
        EmbeddingTable(max_size=0)

    with pytest.raises(ValueError, match="must be strictly positive"):
        EmbeddingTable(max_size=-1)


@given(
    dim=st.integers(min_value=1, max_value=32),
    texts=st.tuples(st.text(), st.text()).filter(lambda x: x[0] != x[1]),
)
def test_embedding_table(dim: int, texts: tuple[str, str]) -> None:
    """Generic test for the embedding table showcasing the various features."""
    # We initialize an embedding table with a max size of 1 to check what happens
    # when the table is full and we try to process an unknown item
    table = EmbeddingTable(dim=dim, max_size=1)
    text, oov = texts

    assert table.max_size == 1

    # When the table is created, it shouldn't have any embeddings
    # and it won't contain any items
    assert table.num_embeddings == 0
    assert not table.contains(text)

    # it will however already have a default embedding
    default = table.default_embedding
    assert tuple(default.shape) == (table.out_dim,)

    # Because the table can still grow, the item we pass to it will increase the
    # number of embeddings in the table, and we can check that the table contains it
    # And the number of embeddings will now be 1
    embedding = table(text)

    assert table.contains(text)
    assert table.num_embeddings == 1

    # because the value was previously unknown, its value will be equal to the default
    # but, it will be a different tensor
    assert tuple(embedding.shape) == (table.out_dim,)
    assert torch.equal(embedding, default)
    assert embedding is not default

    # If we try to get the embedding for the same item again
    other = table(text)

    # the number of embeddings won't have changed
    assert table.contains(text)
    assert table.num_embeddings == 1

    # the values will be the same, as the table hasn't been updated through learning yet
    # and the embeddings will be the same tensor
    assert torch.equal(embedding, other)
    assert embedding is other

    # if now, we want to get the embedding for an out-of-vocabulary token
    assert not table.contains(other)
    assert table.is_full

    oov_embedding = table(oov)

    # the table will still be full, will still contain 1 item, and won't contain the oov
    assert table.is_full
    assert table.num_embeddings == 1
    assert not table.contains(oov)

    # we can also verify that in this case, the embedding returned is in fact the
    # default embedding
    assert oov_embedding is table.default_embedding


@given(
    dim=st.integers(min_value=1, max_value=32),
    texts=st.iterables(st.text(), max_size=64),
)
def test_add_embedding(dim: int, texts: Iterable[str]) -> None:
    """Test what happens when adding embeddings to the table."""
    table = EmbeddingTable(dim=dim, max_size=None)

    # This should be the state of an empty table
    assert table.out_dim == dim
    assert table.max_size is None
    assert table.num_embeddings == 0
    assert not table.is_full

    # Now, we add the items one-by-one
    for text in texts:
        # if the table already contains the item (because it was already added)
        if table.contains(text):
            # the number of embeddings shouldn't change after adding the item
            assert table.num_embeddings == table.add(text).num_embeddings
        else:
            # otherwise, the number of items should increase by exactly one
            assert table.num_embeddings + 1 == table.add(text).num_embeddings

    # and no matter what, since max_size is not set, the table should not be full
    assert not table.is_full


@settings(deadline=None)
@given(
    table=st.builds(
        EmbeddingTable, dim=st.integers(min_value=1, max_value=32), max_size=st.just(1)
    ),
    texts=st.tuples(st.text(), st.text()).filter(lambda x: x[0] != x[1]),
)
def test_embedding_table_learns(table: EmbeddingTable, texts: tuple[str, str]) -> None:
    """Checks that embeddings are learned when added after the optimizer is defined."""
    known, oov = texts
    targets = torch.rand((len(texts), table.out_dim))

    # The optimizer is defined before the table contains any embeddings
    opt = torch.optim.SGD(table.parameters(), lr=0.1)
    assert table.num_embeddings == 0

    loss_fn = nn.MSELoss()

    table.bind_optimizer(opt)

    # We get the embeddings for the first item
    embeddings = [table(known)]
    # And check that the table now contains 1 embedding and is full
    assert table.num_embeddings == table.max_size == 1
    assert table.is_full
    assert table.contains(known)

    # now that we've reached the max size, we process an out-of-vocabulary token
    embeddings.append(table(oov))
    assert table.num_embeddings == table.max_size == 1
    assert not table.contains(oov)

    initial_embeddings = tuple(item.clone() for item in embeddings)

    # Before optimizing, all embeddings should be equal but distinct tensors
    assert torch.equal(initial_embeddings[0], initial_embeddings[1])
    assert initial_embeddings[0] is not initial_embeddings[1]

    # Now we compute the loss
    initial_loss = loss_fn(embeddings[0], targets[0]) + loss_fn(
        embeddings[1], targets[1]
    )

    # And perform an optimization step
    opt.zero_grad()
    initial_loss.backward()
    opt.step()

    # After optimizing, we retrieve the embeddings again and compute the loss
    final_embeddings = (table(known), table(oov))
    final_loss = loss_fn(final_embeddings[0], targets[0]) + loss_fn(
        final_embeddings[1], targets[1]
    )

    # because we've optimized, the embeddings should have changed
    assert not torch.equal(initial_embeddings[0], final_embeddings[0])
    assert not torch.equal(initial_embeddings[1], final_embeddings[1])

    # and we also want to make sure that the embeddings have changed in a different way
    assert not torch.equal(final_embeddings[0], final_embeddings[1])

    # And we check the loss to ensure optimizing resulted in an improvement
    assert float(final_loss.detach()) < float(initial_loss.detach())
