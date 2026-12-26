"""Tests of the identity of a token."""

from dataclasses import replace

import pytest
import torch

from caspr.core.vocabulary import ROWS
from caspr.model.batch import FeatureIds, TokenIds
from caspr.model.identity import IdentityMerge, symbol_table


def ids(*pairs: tuple[int, int]) -> TokenIds:
    """One row of different tokens without features, as numbers of keys and values."""
    table, none = torch.tensor(pairs), torch.tensor([], dtype=torch.long)
    return TokenIds(
        where=torch.arange(len(pairs))[None],
        keys=table[:, 0],
        values=table[:, 1],
        features=FeatureIds(
            tokens=none,
            polarities=none.float(),
            weights=none.float(),
            groups=none,
            group_owners=none,
            group_roles=none,
            group_keys=none,
            depth=0,
        ),
    )


@pytest.mark.spec("IDENTITY-1", "IDENTITY-2")
def test_a_worked_example() -> None:
    """The first line of the table in 3.2.5: [1, 0, 0.6, 0.2], here with a tanh for every number."""
    merge = IdentityMerge(symbols=2, size=4)
    merge.embedding.weight.data = torch.tensor([[1.0, 0.0], [0.6, 0.2]])
    expected = torch.tensor([1.0, 0.0, 0.6, 0.2]).tanh()
    torch.testing.assert_close(merge(ids((0, 1)))[0, 0], expected)


@pytest.mark.spec("IDENTITY-2")
def test_the_whole_space_is_used() -> None:
    """Every fifth of the range from -1 to 1 gets about a fifth of the numbers, and none lies outside."""
    torch.manual_seed(0)
    vectors = IdentityMerge(symbols=2, size=20_000)(ids((0, 1)))
    assert vectors.abs().max() < 1
    assert (torch.histc(vectors, bins=5, min=-1, max=1) / 20_000).tolist() == pytest.approx([0.2] * 5, abs=0.02)


@pytest.mark.spec("IDENTITY-3")
def test_a_symbol_is_the_same_as_key_and_as_value() -> None:
    """With the same symbol twice, both halves are equal."""
    first, second = IdentityMerge(symbols=5, size=16)(ids((3, 3))).chunk(2, dim=-1)
    torch.testing.assert_close(first, second)


def test_an_odd_size_is_refused() -> None:
    """It can't be split into two halves."""
    with pytest.raises(ValueError, match="has to be even"):
        IdentityMerge(symbols=5, size=7)


@pytest.mark.spec("IDENTITY-4")
def test_a_token_with_features_is_refused() -> None:
    """Ignoring what was declared would make experiment A meaningless without anyone noticing."""
    plain, one = ids((0, 1), (0, 2)), torch.tensor([0])
    declared = FeatureIds(
        tokens=torch.tensor([1]),
        polarities=torch.ones(1),
        weights=torch.ones(1),
        groups=one,
        group_owners=one,
        group_roles=one,
        group_keys=one,
        depth=1,
    )
    with pytest.raises(ValueError, match="tokens with features"):
        IdentityMerge(symbols=5, size=16)(replace(plain, features=declared))


def unknown(which: int, *, row: int = 1) -> int:
    """The number of an unknown symbol that uses this row."""
    return row + ROWS * which


@pytest.mark.spec("IDENTITY-6")
def test_unknown_symbols_share_a_part_and_have_a_part_of_their_own() -> None:
    """Two unknown languages are closer to each other than to a random symbol, and never the same."""
    torch.manual_seed(0)
    table = symbol_table(symbols=3, size=2048)
    known, shared, one, again, other = table(torch.tensor([0, 1, unknown(5), unknown(5), unknown(6)]))
    assert torch.equal(one, again)
    assert torch.linalg.vector_norm(one - shared).item() == pytest.approx(
        torch.linalg.vector_norm(known).item(), rel=0.05
    )
    alike = torch.cosine_similarity(torch.stack([one, one, one]), torch.stack([shared, other, known]))
    assert alike.tolist() == pytest.approx([0.5**0.5, 0.5, 0], abs=0.1)


@pytest.mark.spec("IDENTITY-6")
def test_the_shared_part_learns_from_every_unknown_symbol() -> None:
    """Only the part of its own is fixed."""
    table = symbol_table(symbols=2, size=4)
    table(torch.tensor([unknown(5), unknown(6)])).sum().backward()
    assert table.weight.grad is not None
    assert table.weight.grad.tolist() == [[0, 0], [2, 2]]


@pytest.mark.spec("IDENTITY-5")
def test_the_table_can_grow() -> None:
    """The old rows stay, and a new one starts with the vector that the symbol had. After that it learns on its own."""
    table = symbol_table(symbols=2, size=4)
    before = table.weight.detach().clone()
    as_unknown = table(torch.tensor([unknown(5), unknown(6)])).detach()
    table.add_copies([unknown(5), unknown(6)])
    assert table.weight.equal(torch.cat([before, as_unknown]))
    table(torch.tensor([3])).sum().backward()
    assert table.weight.grad is not None
    assert table.weight.grad.any(dim=1).tolist() == [False, False, False, True]


@pytest.mark.spec("IDENTITY-7")
def test_a_row_can_be_the_average_of_others() -> None:
    """Row 0 becomes the average of 1 and 2. Row 3 is in no group, and stays."""
    table = symbol_table(symbols=4, size=4)
    table.weight.data = torch.tensor([[9.0, 9.0], [1.0, 2.0], [3.0, 6.0], [5.0, 5.0]])
    table.set_averages(torch.tensor([1, 2]), torch.tensor([0, 0]))
    assert table.weight.tolist() == [[2, 4], [1, 2], [3, 6], [5, 5]]
