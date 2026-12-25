"""Tests of the identity of a token."""

import pytest
import torch

from caspr.model.batch import TokenIds
from caspr.model.identity import IdentityMerge


def ids(*pairs: tuple[int, int]) -> TokenIds:
    """One row of tokens, as numbers of keys and values."""
    table = torch.tensor([pairs])
    return TokenIds(keys=table[..., 0], values=table[..., 1])


@pytest.mark.spec("IDENTITY-1", "IDENTITY-2")
def test_a_worked_example() -> None:
    """The first line of the table in 3.2.5: [1, 0, 0.6, 0.2], here scaled to length 1."""
    merge = IdentityMerge(symbols=2, size=4)
    merge.embedding.weight.data = torch.tensor([[1.0, 0.0], [0.6, 0.2]])
    expected = torch.tensor([1.0, 0.0, 0.6, 0.2]) / 1.4**0.5
    torch.testing.assert_close(merge(ids((0, 1)))[0, 0], expected)


@pytest.mark.spec("IDENTITY-2")
def test_every_vector_has_length_one() -> None:
    """So distances only depend on direction. Thesis: 3.5.1."""
    lengths = IdentityMerge(symbols=5, size=16)(ids((0, 1), (0, 2), (3, 4))).norm(dim=-1)
    torch.testing.assert_close(lengths, torch.ones(1, 3))


@pytest.mark.spec("IDENTITY-3")
def test_a_symbol_is_the_same_as_key_and_as_value() -> None:
    """With the same symbol twice, both halves are equal."""
    first, second = IdentityMerge(symbols=5, size=16)(ids((3, 3))).chunk(2, dim=-1)
    torch.testing.assert_close(first, second)


def test_an_odd_size_is_refused() -> None:
    """It can't be split into two halves."""
    with pytest.raises(ValueError, match="has to be even"):
        IdentityMerge(symbols=5, size=7)
