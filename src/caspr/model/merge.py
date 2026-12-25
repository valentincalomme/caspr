"""Merges a token and its features into one vector.

Spec: specs/model/merge.md
"""

from typing import Protocol, override

import torch
from torch import Tensor, nn
from torch.nn import functional

from caspr.model.batch import FeatureIds, TokenIds
from caspr.model.identity import identities, symbol_table


class Gates(Protocol):
    """Says how much of every number of a group is let through."""

    def __call__(self, token_keys: Tensor, roles: Tensor, feature_keys: Tensor, /) -> Tensor:
        """Take three embeddings per group, and return numbers from 0 to 1, of shape (groups, size)."""


class LearnedGates(nn.Module):
    """Computes gates from the kind of relation, so that a new token can use them right away."""

    def __init__(self, *, size: int) -> None:
        """Start with every gate half open."""
        super().__init__()
        self.linear = nn.Linear(3 * (size // 2), size)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    @override
    def forward(self, token_keys: Tensor, roles: Tensor, feature_keys: Tensor) -> Tensor:
        return torch.sigmoid(self.linear(torch.cat([token_keys, roles, feature_keys], dim=-1)))


class GatedMerge(nn.Module):
    """Averages features per group, lets part of each average through, and adds that to the identity.

    A feature is embedded in the same way as the token itself, with its own features. A token can't contain itself, so
    this always ends. What is known can run in circles, and `Declare` in `caspr.data.features` cuts those off.
    """

    def __init__(self, *, symbols: int, size: int, gates: Gates) -> None:
        """Take the gates as they are."""
        super().__init__()
        self.embedding = symbol_table(symbols=symbols, size=size)
        self.gates = gates

    @override
    def forward(self, tokens: TokenIds) -> Tensor:
        features = tokens.features
        identity = identities(self.embedding, tokens)
        gates = self.gates(
            self.embedding(tokens.keys[features.group_owners]),
            self.embedding(features.group_roles),
            self.embedding(features.group_keys),
        )
        described = torch.zeros(len(identity), 1, dtype=torch.bool, device=identity.device)
        described[features.group_owners] = True
        # The vector of a token needs those of its features, and theirs those of their own features. All tokens take a
        # step at once, so after as many steps as the longest chain has, every vector is what recursion would give
        vectors = identity
        for _ in range(features.depth):
            let_through = gates * _averages(vectors, features)
            merged = functional.normalize(identity.index_add(0, features.group_owners, let_through), dim=-1)
            vectors = torch.where(described, merged, identity)
        return functional.normalize(vectors, dim=-1)[tokens.where]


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
