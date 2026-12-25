"""Turns requests into tensors."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from caspr.core.requests import PlacedToken, Request
from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import Vocabulary


@dataclass(frozen=True, kw_only=True)
class FeatureIds:
    """The features of all tokens in a table, in groups. Every number of a token is its row in that table."""

    tokens: Tensor
    polarities: Tensor
    weights: Tensor
    groups: Tensor
    group_owners: Tensor
    group_roles: Tensor
    group_keys: Tensor
    depth: int  # of the longest chain: 2 if a feature has a feature

    def to(self, device: torch.device) -> FeatureIds:
        """Copy the tensors to a device."""
        return FeatureIds(
            tokens=self.tokens.to(device),
            polarities=self.polarities.to(device),
            weights=self.weights.to(device),
            groups=self.groups.to(device),
            group_owners=self.group_owners.to(device),
            group_roles=self.group_roles.to(device),
            group_keys=self.group_keys.to(device),
            depth=self.depth,
        )


@dataclass(frozen=True, kw_only=True)
class TokenIds:
    """A table with every distinct token once, and for every place which row of the table stands there."""

    where: Tensor
    keys: Tensor
    values: Tensor
    unknowns: Tensor  # the number that the value would have if it were new
    features: FeatureIds

    def to(self, device: torch.device) -> TokenIds:
        """Copy the tensors to a device."""
        return TokenIds(
            where=self.where.to(device),
            keys=self.keys.to(device),
            values=self.values.to(device),
            unknowns=self.unknowns.to(device),
            features=self.features.to(device),
        )


@dataclass(frozen=True, kw_only=True)
class Places:
    """Where tokens start and end, and which ones are really there. All of shape (rows, tokens)."""

    starts: Tensor
    ends: Tensor
    present: Tensor

    def to(self, device: torch.device) -> Places:
        """Copy the tensors to a device."""
        return Places(starts=self.starts.to(device), ends=self.ends.to(device), present=self.present.to(device))


@dataclass(frozen=True, kw_only=True)
class Batch:
    """Requests as tensors: one row per request, and one list of candidates for all of them."""

    inputs: TokenIds
    input_places: Places
    tasks: TokenIds
    task_places: Places
    candidates: TokenIds
    allowed: Tensor
    candidate_tokens: tuple[Token, ...]

    def to(self, device: torch.device) -> Batch:
        """Copy the tensors to a device."""
        return Batch(
            inputs=self.inputs.to(device),
            input_places=self.input_places.to(device),
            tasks=self.tasks.to(device),
            task_places=self.task_places.to(device),
            candidates=self.candidates.to(device),
            allowed=self.allowed.to(device),
            candidate_tokens=self.candidate_tokens,
        )


def make_batch(requests: Sequence[Request], vocabulary: Vocabulary) -> Batch:
    """Put requests in one batch, also if their lengths and candidates differ."""
    inputs, input_places = _placed([request.input.tokens for request in requests], vocabulary)
    tasks, task_places = _placed([(request.task,) for request in requests], vocabulary)
    candidates = tuple(dict.fromkeys(token for request in requests for token in request.candidates))
    allowed = [[token in request.candidates for token in candidates] for request in requests]
    return Batch(
        inputs=inputs,
        input_places=input_places,
        tasks=tasks,
        task_places=task_places,
        candidates=token_ids([candidates], vocabulary),
        allowed=torch.tensor(allowed),
        candidate_tokens=candidates,
    )


def with_unknown_values(batch: Batch, *, share: float) -> Batch:
    """Make the value of some tokens in the inputs unknown. Their keys and features stay.

    The choice is made once per token, so a letter is unknown everywhere in the batch, as a new letter would be.
    """
    inputs = batch.inputs
    chosen = (torch.rand(len(inputs.values)) < share).to(inputs.values.device)
    return replace(batch, inputs=replace(inputs, values=torch.where(chosen, inputs.unknowns, inputs.values)))


def _placed(rows: Sequence[Sequence[PlacedToken]], vocabulary: Vocabulary) -> tuple[TokenIds, Places]:
    """Fill up short rows by repeating their first token, marked as absent."""
    longest = max(len(row) for row in rows)
    full = [[*row, *[row[0]] * (longest - len(row))] for row in rows]
    places = Places(
        starts=torch.tensor([[placed.start for placed in row] for row in full]),
        ends=torch.tensor([[placed.end for placed in row] for row in full]),
        present=torch.tensor([[position < len(row) for position in range(longest)] for row in rows]),
    )
    return token_ids([[placed.token for placed in row] for row in full], vocabulary), places


def token_ids(rows: Sequence[Sequence[Token]], vocabulary: Vocabulary) -> TokenIds:
    """Look up the numbers of tokens and of everything their features point to. All rows are equally long."""
    table = _with_features(token for row in rows for token in row)
    return TokenIds(
        where=torch.tensor([[table[token] for token in row] for row in rows]),
        keys=_numbers(vocabulary.key(token) for token in table),
        values=_numbers(vocabulary.value(token) for token in table),
        unknowns=_numbers(vocabulary.unknown(token) for token in table),
        features=_feature_ids(table, vocabulary),
    )


def _with_features(tokens: Iterable[Token]) -> dict[Token, int]:
    """Number every distinct token, and those that their features point to, at every level."""
    table: dict[Token, int] = {}
    waiting = list(dict.fromkeys(tokens))
    while waiting:
        token = waiting.pop()
        if token not in table:
            table[token] = len(table)
            waiting.extend(feature.token for feature in token.features)
    return table


def _feature_ids(table: Mapping[Token, int], vocabulary: Vocabulary) -> FeatureIds:
    """Group the features of every token by role and key."""
    groups: dict[tuple[Token, int, int], list[Feature]] = {}
    for token in table:
        for feature in token.features:
            group = (token, vocabulary.value(feature.role), vocabulary.key(feature.token))
            groups.setdefault(group, []).append(feature)
    for (token, _, _), members in groups.items():
        if not any(feature.weight for feature in members):
            msg = f"'{token}' has {members[0].role} {members[0].token.key} features, and all of them have weight 0"
            raise ValueError(msg)
    features = [(number, feature) for number, members in enumerate(groups.values()) for feature in members]
    return FeatureIds(
        tokens=_numbers(table[feature.token] for _, feature in features),
        polarities=torch.tensor([feature.polarity for _, feature in features]),
        weights=torch.tensor([feature.weight for _, feature in features]),
        groups=_numbers(number for number, _ in features),
        group_owners=_numbers(table[token] for token, _, _ in groups),
        group_roles=_numbers(role for _, role, _ in groups),
        group_keys=_numbers(key for _, _, key in groups),
        depth=max(map(_depth, table)),
    )


def _depth(token: Token) -> int:
    """Count how many features one can follow, one after another."""
    return max((1 + _depth(feature.token) for feature in token.features), default=0)


def _numbers(numbers: Iterable[int]) -> Tensor:
    """Whole numbers, also if there are none."""
    return torch.tensor(list(numbers), dtype=torch.long)
