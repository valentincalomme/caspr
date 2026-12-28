"""Merges a token and its features into one vector.

Spec: specs/model/merge.md
"""

from dataclasses import replace
from typing import Protocol, override

import torch
from torch import Tensor, nn
from torch.nn import functional

from caspr.model.batch import FeatureIds, TokenIds
from caspr.model.identity import identities, spread_evenly, symbol_table


class Gates(Protocol):
    """Says how much every number of a source counts, compared with the other sources of the same token."""

    def __call__(self, token_keys: Tensor, roles: Tensor, feature_keys: Tensor, /) -> Tensor:
        """Take three embeddings per source, and return numbers above 0, of shape (sources, size)."""


class LearnedGates(nn.Module):
    """Computes gates from the kind of relation, so that a new token can use them right away."""

    def __init__(self, *, size: int) -> None:
        """Start with equal gates."""
        super().__init__()
        self.linear = nn.Linear(3 * (size // 2), size)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    @override
    def forward(self, token_keys: Tensor, roles: Tensor, feature_keys: Tensor) -> Tensor:
        return torch.exp(self.linear(torch.cat([token_keys, roles, feature_keys], dim=-1)))


class ClosingGates(LearnedGates):
    """Lets a part of every number through, from 0 to 1. Starts half open."""

    @override
    def forward(self, token_keys: Tensor, roles: Tensor, feature_keys: Tensor) -> Tensor:
        return torch.sigmoid(self.linear(torch.cat([token_keys, roles, feature_keys], dim=-1)))


class GatedMerge(nn.Module):
    """Takes a weighted average of a token and its groups of features, with separate weights for every number.

    A feature is embedded in the same way as the token itself, with its own features. A token can't contain itself, so
    this always ends. What is known can run in circles, and `Declare` in `caspr.data.features` cuts those off.
    """

    def __init__(self, *, symbols: int, size: int, gates: Gates) -> None:
        """Take the gates as they are."""
        super().__init__()
        self.embedding = symbol_table(symbols=symbols, size=size)
        self.itself = nn.Parameter(spread_evenly(1, size // 2))  # stands where a role would, in the gates of the token
        self.gates = gates

    @override
    def forward(self, tokens: TokenIds) -> Tensor:
        return torch.tanh(self.average(tokens))[tokens.where]

    def average(self, tokens: TokenIds) -> Tensor:
        """Return what comes before the tanh, for every token in the table."""
        features = tokens.features
        identity, owners = identities(self.embedding, tokens), features.group_owners
        keys = self.embedding(tokens.keys)
        own_gates = self.gates(keys, self.itself.expand_as(keys), keys)
        gates = self.gates(keys[owners], self.embedding(features.group_roles), self.embedding(features.group_keys))
        return _average(identity, features, own_gates, gates)


class UngroupedMerge(nn.Module):
    """The same weighted average, without groups: all features of a token are one group, whatever their role and key.

    Only here to compare with: it shows what the groups are worth.
    """

    def __init__(self, *, symbols: int, size: int, gates: Gates) -> None:
        """Take the gates as they are. They only see the key of the token, and whether it is about its features."""
        super().__init__()
        self.embedding = symbol_table(symbols=symbols, size=size)
        self.itself = nn.Parameter(spread_evenly(1, size // 2))
        self.features = nn.Parameter(spread_evenly(1, size // 2))
        self.gates = gates

    @override
    def forward(self, tokens: TokenIds) -> Tensor:
        return torch.tanh(self.average(tokens))[tokens.where]

    def average(self, tokens: TokenIds) -> Tensor:
        """Return what comes before the tanh, for every token in the table."""
        features = tokens.features
        owners, groups = features.group_owners.unique(return_inverse=True)
        together = replace(features, groups=groups[features.groups], group_owners=owners)
        keys = self.embedding(tokens.keys)
        own_gates, gates = (
            self.gates(some, kind.expand_as(some), kind.expand_as(some))
            for some, kind in ((keys, self.itself), (keys[owners], self.features))
        )
        return _average(identities(self.embedding, tokens), together, own_gates, gates)


class AddedMerge(nn.Module):
    """Adds the average of every group to the token, and scales the result to length 1. Gates let a part through.

    Only here to compare with: it was the merge until 26 December 2026.
    """

    def __init__(self, *, symbols: int, size: int, gates: Gates) -> None:
        """Take the gates as they are."""
        super().__init__()
        self.embedding = symbol_table(symbols=symbols, size=size)
        self.gates = gates

    @override
    def forward(self, tokens: TokenIds) -> Tensor:
        features = tokens.features
        identity, owners = functional.normalize(identities(self.embedding, tokens), dim=-1), features.group_owners
        gates = self.gates(
            self.embedding(tokens.keys)[owners],
            self.embedding(features.group_roles),
            self.embedding(features.group_keys),
        )
        vectors = identity
        for _ in range(features.depth):
            vectors = functional.normalize(identity.index_add(0, owners, gates * _averages(vectors, features)), dim=-1)
        return vectors[tokens.where]


def _average(identity: Tensor, features: FeatureIds, own_gates: Tensor, gates: Tensor) -> Tensor:
    """Average every token with its groups. Only the share of a gate in the sum of all gates of a token counts."""
    owners = features.group_owners
    shares = gates / own_gates.index_add(0, owners, gates)[owners]
    # The vector of a token needs those of its features, and theirs those of their own features. All tokens take a
    # step at once, so after as many steps as the longest chain has, every vector is what recursion would give
    vectors = identity
    for _ in range(features.depth):
        # The average, written as moves away from the identity: a token without features stays exactly where it is
        moves = shares * (_averages(vectors, features) - identity[owners])
        vectors = identity.index_add(0, owners, moves)
    return vectors


def _averages(vectors: Tensor, features: FeatureIds) -> Tensor:
    """Return one vector per group: the weighted average of its features, each with its polarity applied."""
    key_half, value_half = vectors[features.tokens].chunk(2, dim=-1)
    applied = torch.cat([key_half, features.polarities[:, None] * value_half], dim=-1)
    groups = len(features.group_owners)
    total = applied.new_zeros(groups, applied.shape[-1]).index_add(
        0, features.groups, features.weights[:, None] * applied
    )
    weight = applied.new_zeros(groups).index_add(0, features.groups, features.weights)
    return total / weight[:, None]
