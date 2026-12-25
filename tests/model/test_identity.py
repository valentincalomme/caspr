"""Tests of the identity of a token."""

from dataclasses import replace

import pytest
import torch

from caspr.model.batch import FeatureIds, TokenIds
from caspr.model.identity import IdentityMerge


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
