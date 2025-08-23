import pytest
import torch
from hypothesis import assume, given, settings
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
@pytest.mark.parametrize("binds", [True, False])
@given(
    table=st.builds(EmbeddingTable, dim=st.integers(min_value=1, max_value=32)),
    text=st.text(),
)
def test_embedding_table_learns(
    table: EmbeddingTable, text: str, *, binds: bool
) -> None:
    """Checks that embeddings are learned when added after the optimizer is defined."""
    target = torch.rand(table.out_dim)

    # The optimizer is defined before the table contains any embeddings
    assert table.num_embeddings == 0
    opt = torch.optim.SGD(table.parameters(), lr=0.1)

    if binds:
        table.bind_optimizer(opt)

    loss_fn = nn.MSELoss()

    initial_embedding = table(text).clone()
    initial_loss = loss_fn(initial_embedding, target).clone()

    # although rare, it wouldn't be interesting as the loss would be 0.0
    assume(not torch.equal(target, initial_embedding))

    opt.zero_grad()
    initial_loss.backward()
    opt.step()

    final_embedding = table(text).clone()
    final_loss = loss_fn(final_embedding, target).clone()

    # Show that whether we bind is responsible for the success of the test
    if binds:
        assert not torch.equal(initial_embedding, final_embedding)
        assert float(final_loss.detach()) < float(initial_loss.detach())
    else:
        assert torch.equal(initial_embedding, final_embedding)
        assert float(final_loss.detach()) == float(initial_loss.detach())
