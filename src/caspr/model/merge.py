"""Merges a token and its features into one vector.

Spec: specs/model/merge.md
"""

from typing import Protocol, override

import torch
from torch import Tensor, nn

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
        features = tokens.features
        identity, owners = identities(self.embedding, tokens), features.group_owners
        keys = self.embedding(tokens.keys)
        own_gates = self.gates(keys, self.itself.expand_as(keys), keys)
        gates = self.gates(keys[owners], self.embedding(features.group_roles), self.embedding(features.group_keys))
        shares = gates / own_gates.index_add(0, owners, gates)[owners]
        # The vector of a token needs those of its features, and theirs those of their own features. All tokens take a
        # step at once, so after as many steps as the longest chain has, every vector is what recursion would give
        vectors = identity
        for _ in range(features.depth):
            # The average, written as moves away from the identity: a token without features stays exactly where it is
            moves = shares * (_averages(vectors, features) - identity[owners])
            vectors = identity.index_add(0, owners, moves)
        return torch.tanh(vectors)[tokens.where]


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
