import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.embedder import EmbeddingBank, EmbeddingTable


@given(dim=st.integers(min_value=0))
def test_embedding_bank_invalid_initialization(dim: int) -> None:
    """Test initializing an EmbeddingBank with a negative dimension."""
    with pytest.raises(ValueError, match="Invalid dimension"):
        EmbeddingBank(dim=-dim)


@given(dim=st.integers(min_value=1, max_value=32))
def test_add_invalid_table(dim: int) -> None:
    bank = EmbeddingBank(dim=dim)
    with pytest.raises(ValueError, match="Dimension mismatch"):
        bank.add(key="Some valid key.", table=EmbeddingTable(dim=dim + 1))


@given(
    key=st.text(),
    bank=st.builds(EmbeddingBank, dim=st.integers(min_value=1, max_value=32)),
)
def test_add_table(key: str, bank: EmbeddingBank) -> None:
    """Test adding a table to the bank."""
    # by default, the bank has no tables
    assert len(bank.tables) == 0

    bank.add(key=key)

    # After we've added one, it should have exactly 1 table, which is empty
    assert len(bank.tables) == 1
    assert len(bank.tables[key].embeddings) == 0
    assert bank.tables[key].out_dim == bank.out_dim

    # if we try to add a table for the same key, nothing happens
    bank.add(key=key)
    assert len(bank.tables) == 1

    # but if we try to override that table, an error is raised
    with pytest.raises(ValueError, match="Invalid table override"):
        bank.add(key=key, table=EmbeddingTable(dim=bank.out_dim))

    # however, adding a table for a different key is perfectly valid
    # and the table may be initialized
    table = EmbeddingTable(dim=bank.out_dim).add("Some item.")
    new_key = key + "_new"
    bank.add(key=new_key, table=table)

    assert len(bank.tables) == len([key, new_key])
    assert bank.tables[new_key] is table
    assert len(bank.tables[new_key].embeddings) == 1


@given(dim=st.integers(min_value=1, max_value=32), key=st.text(), value=st.text())
def test_embedding_bank(dim: int, key: str, value: str) -> None:
    """Generic embedding bank tests."""
    bank = EmbeddingBank(dim=dim)

    # the dimension shouldn't be modified during initialization
    assert bank.out_dim == dim

    # by default, an embedding table doesn't have any tables
    assert len(bank.tables) == 0

    # If we get an embedding from a bank
    embedding = bank(key=key, value=value)

    # the bank now must have one table linked to the key we provided
    assert len(bank.tables) == 1
    assert len(bank.tables[key].embeddings) == 1
    # and by default, the added tables do not have a maximum size
    assert bank.tables[key].max_size is None
    assert bank.contains(key)

    # as the table created doesn't have a maximum size, the embedding returned is not
    # the out-of-vocabulary token
    assert embedding is not bank.tables[key].reserved["oov"]

    # it must have the right shape
    assert tuple(embedding.shape) == (bank.out_dim,)
