from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn, optim, rand

from caspr.embedder import EmbeddingTable

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor


@given(
    dim=st.integers(min_value=1, max_value=32),
    max_size=st.none() | st.integers(min_value=1),
)
def test_init_embedding_table(dim: int, max_size: int | None) -> None:
    """Ensure initialization works with valid values."""
    table = EmbeddingTable(dim=dim, max_size=max_size)

    assert table.out_dim == dim
    assert table.max_size == max_size


@given(arg=st.sampled_from(["dim", "max_size"]), val=st.integers(min_value=0))
def test_invalid_embedding_table_initialization(arg: str, val: int) -> None:
    with pytest.raises(ValueError, match="must be strictly positive"):
        EmbeddingTable(**{arg: -val})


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
    assert len(table.embeddings) == 0
    assert not table.contains(text)
    assert not table.contains(oov)

    # it will however already have a default embedding
    default = table.reserved["oov"]
    assert tuple(default.shape) == (table.out_dim,)

    # Because the table can still grow, the item we pass to it will increase the
    # number of embeddings in the table, and we can check that the table contains it
    # And the number of embeddings will now be 1
    embedding = table(text)

    assert table.contains(text)
    assert len(table.embeddings) == 1
    assert tuple(embedding.shape) == (table.out_dim,)

    # Because there is still room in the table, we do not return the oov
    assert embedding is not table.reserved["oov"]

    # If we try to get the embedding for the same item again
    other: Tensor = table(text)

    # the number of embeddings won't have changed
    assert table.contains(text)
    assert len(table.embeddings) == 1

    # the values won't be the same as we are now accessing the embedding that was
    # created when we attempted to access the item the first time
    assert embedding is other

    # if now, we want to get the embedding for an out-of-vocabulary token
    assert not table.contains(oov)
    assert table.is_full

    # the table will still be full, will still contain 1 item, and won't contain the oov
    assert table.is_full
    assert len(table.embeddings) == 1
    assert not table.contains(oov)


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
    assert len(table.embeddings) == 0
    assert not table.is_full

    # Now, we add the items one-by-one
    for text in texts:
        # if the table already contains the item (because it was already added)
        assert len(table.embeddings) + int(not table.contains(text)) == len(
            table.add(text).embeddings
        )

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
    targets = rand((len(texts), table.out_dim))

    # The optimizer is defined before the table contains any embeddings
    opt = optim.SGD(table.parameters(), lr=0.1)
    assert len(table.embeddings) == 0

    loss_fn = nn.MSELoss()

    table.bind_optimizer(opt)

    # We get the embeddings for the first item
    embeddings = [table(known)]
    # And check that the table now contains 1 embedding and is full
    assert len(table.embeddings) == table.max_size == 1
    assert table.is_full
    assert table.contains(known)

    # now that we've reached the max size, we process an out-of-vocabulary token
    embeddings.append(table(oov))
    assert len(table.embeddings) == table.max_size == 1
    assert not table.contains(oov)

    initial_embeddings = tuple(item.clone() for item in embeddings)

    # embeddings shouldn't be the same tensor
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
    assert not initial_embeddings[0].equal(final_embeddings[0])
    assert not initial_embeddings[1].equal(final_embeddings[1])

    # and we also want to make sure that the embeddings have changed in a different way
    assert not final_embeddings[0].equal(final_embeddings[1])

    # And we check the loss to ensure optimizing resulted in an improvement
    assert float(final_loss.detach()) < float(initial_loss.detach())


@settings(deadline=None)
@given(
    table=st.builds(
        EmbeddingTable, dim=st.integers(min_value=1, max_value=32), max_size=st.just(1)
    ),
    texts=st.tuples(st.text(), st.text(), st.text()).filter(
        lambda x: len(x) == len(set(x))
    ),
)
def test_oov_embedding(table: EmbeddingTable, texts: tuple[str, str, str]) -> None:
    """Test behaviour related to out-of-vocabulary tokens."""
    in_vocab, oov1, oov2 = texts

    # at first, the table doesn't have any embeddings
    assert len(table.embeddings) == 0

    # adding an item to the table makes it full
    in_vocab_embedding = table(in_vocab)
    assert table.contains(in_vocab)
    assert len(table.embeddings) == 1
    assert table.is_full

    # Now, if we try to access an out-of-vocabulary token
    assert not table.contains(oov1)
    oov1_embedding = table(oov1)
    # its value will be different than the one we got before
    assert oov1_embedding is not in_vocab_embedding
    assert not oov1_embedding.equal(in_vocab_embedding)

    # and it also won't be exactly the same as a different out-of-vocabulary token
    # as we add an epsilon to break up symmetry
    assert not table.contains(oov2)
    oov2_embedding = table(oov2)

    assert oov2_embedding is not in_vocab_embedding
    assert not oov2_embedding.equal(in_vocab_embedding)

    assert oov1_embedding is not oov2_embedding
    assert not oov1_embedding.equal(oov2_embedding)

    # but, if we try to access the same out-of-vocabulary item again, it should return
    # the same value
    assert table(oov1).equal(oov1_embedding)
    assert table(oov2).equal(oov2_embedding)
