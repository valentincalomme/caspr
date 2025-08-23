from itertools import starmap

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from caspr.embedder import EmbeddingTable


@given(
    dim=st.integers(min_value=1, max_value=32),
    max_size=st.none() | st.integers(min_value=1),
    text=st.text(),
)
def test_embedding_table(dim: int, max_size: int | None, text: str) -> None:
    """Generic test for the embedding table."""
    table = EmbeddingTable(dim=dim, max_size=max_size)

    embedding = table(text)
    other = table(text)

    assert torch.equal(embedding, other)
    assert tuple(embedding.shape) == (dim,)


@given(
    dim=st.integers(min_value=1, max_value=32),
    texts=st.tuples(st.text(), st.text(), st.text()).filter(
        lambda x: len(set(x)) == len(x)
    ),
)
def test_embedding_table_exceeds_max_size(dim: int, texts: tuple[str, str]) -> None:
    """Check that the default embedding is returned when the max size is reached."""
    table = EmbeddingTable(dim=dim, max_size=1)
    embedding = table(texts[0])

    assert table.num_embeddings == table.max_size
    assert tuple(embedding.shape) == (dim,)

    other = table(texts[1])

    assert table.num_embeddings == table.max_size
    assert tuple(other.shape) == (dim,)

    another = table(texts[1])

    assert table.num_embeddings == table.max_size
    assert tuple(another.shape) == (dim,)

    # Because the embeddings haven't been learned yet, all embeddings will be equal
    assert torch.equal(other, another)
    assert torch.equal(embedding, other)

    # But the tensors themselves won't be the same
    assert embedding is not other
    # unless the vectors are both out-of-vocabulary
    assert other is another


@given(
    dim=st.integers(min_value=1, max_value=32),
    texts=st.tuples(st.text(), st.text()).filter(lambda x: len(set(x)) == len(x)),
)
def test_embedding_table_grows(dim: int, texts: tuple[str, str]) -> None:
    """Generic test for the embedding table."""
    table = EmbeddingTable(dim=dim, max_size=None)

    assert table.max_size is None
    assert table.out_dim == dim
    assert table.num_embeddings == 0

    embedding = table(texts[0])

    assert table.out_dim == dim
    assert table.num_embeddings == 1
    assert tuple(embedding.shape) == (dim,)

    same = table(texts[0])

    assert table.out_dim == dim
    assert table.num_embeddings == 1
    assert tuple(embedding.shape) == (dim,)

    other = table(texts[1])

    assert tuple(other.shape) == (dim,)
    assert table.out_dim == dim
    assert table.num_embeddings == len(texts)

    assert torch.equal(embedding, same)
    assert torch.equal(embedding, other)

    assert embedding is same
    assert embedding is not other


@given(
    dim=st.integers(min_value=1, max_value=2048),
    max_size=st.none() | st.integers(min_value=1),
)
def test_init_embedding_table(dim: int, max_size: int | None) -> None:
    """Ensure initialization works with valid values and raises with invalid values."""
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


@settings(deadline=None)
@given(
    table=st.builds(
        EmbeddingTable, dim=st.integers(min_value=1, max_value=32), max_size=st.just(2)
    ),
    texts=st.tuples(st.text(), st.text(), st.text()).filter(
        lambda x: len(set(x)) == len(x)
    ),
)
def test_embedding_table_learns(
    table: EmbeddingTable, texts: tuple[str, str, str]
) -> None:
    """Checks that embeddings are learned when added after the optimizer is defined."""
    first, second, oov = texts
    targets = torch.rand((len(texts), table.out_dim))

    # The optimizer is defined before the table contains any embeddings
    opt = torch.optim.SGD(table.parameters(), lr=0.1)
    assert table.num_embeddings == 0

    loss_fn = nn.MSELoss()

    table.bind_optimizer(opt)

    # We get the embeddings for the first item
    embeddings = [table(first)]
    # And check that the table now contains 1 embedding
    assert table.num_embeddings == len(embeddings)

    # we then process the second item, and check that there are 2 embeddings
    embeddings.append(table(second))
    assert table.num_embeddings == table.max_size

    # now that we've reached the max size, all new tokens will map to the oov embedding
    embeddings.append(table(oov))
    assert table.num_embeddings == table.max_size

    initial_embeddings = tuple(item.clone() for item in embeddings)

    # Before we've optimized anything, all embeddings should have the same value
    assert torch.equal(initial_embeddings[0], initial_embeddings[1])
    assert torch.equal(initial_embeddings[1], initial_embeddings[2])

    # But should be 3 distinct tensors
    assert initial_embeddings[0] is not initial_embeddings[1]
    assert initial_embeddings[0] is not initial_embeddings[2]

    initial_loss = (
        loss_fn(embeddings[0], targets[0])
        + loss_fn(embeddings[1], targets[1])
        + loss_fn(embeddings[2], targets[2])
    )

    opt.zero_grad()
    initial_loss.backward()
    opt.step()

    final_embeddings = tuple(table(item) for item in texts)

    final_loss = (
        loss_fn(final_embeddings[0], targets[0])
        + loss_fn(final_embeddings[1], targets[1])
        + loss_fn(final_embeddings[2], targets[2])
    )

    # Check that none of the initial embeddings are equal to the final embeddings
    # which shows that all embeddings have been updated, including the oov one
    assert not any(
        starmap(torch.equal, zip(initial_embeddings, final_embeddings, strict=True))
    )

    # and we also check that all 3 embeddings, after being learned, are different
    # because they all had different targets. So, even though they had the same
    # initial values, they all ended up being updated in different directions
    assert not torch.equal(final_embeddings[0], final_embeddings[1])
    assert not torch.equal(final_embeddings[0], final_embeddings[2])
    assert not torch.equal(final_embeddings[1], final_embeddings[2])

    # And we make sure that learning actually resulted in a lower loss
    assert float(final_loss.detach()) < float(initial_loss.detach())
