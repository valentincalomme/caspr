"""Turns requests into tensors.

Spec: specs/model/batch.md
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from caspr.core.requests import PlacedToken, Request
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary


@dataclass(frozen=True, kw_only=True)
class TokenIds:
    """The numbers of keys and values, in two tensors of the same shape."""

    keys: Tensor
    values: Tensor

    def to(self, device: torch.device) -> TokenIds:
        """Copy the tensors to a device."""
        return TokenIds(keys=self.keys.to(device), values=self.values.to(device))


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
        candidates=_ids([candidates], vocabulary),
        allowed=torch.tensor(allowed),
        candidate_tokens=candidates,
    )


def _placed(rows: Sequence[Sequence[PlacedToken]], vocabulary: Vocabulary) -> tuple[TokenIds, Places]:
    """Fill up short rows by repeating their first token, marked as absent."""
    longest = max(len(row) for row in rows)
    full = [[*row, *[row[0]] * (longest - len(row))] for row in rows]
    places = Places(
        starts=torch.tensor([[placed.start for placed in row] for row in full]),
        ends=torch.tensor([[placed.end for placed in row] for row in full]),
        present=torch.tensor([[position < len(row) for position in range(longest)] for row in rows]),
    )
    return _ids([[placed.token for placed in row] for row in full], vocabulary), places


def _ids(rows: Sequence[Sequence[Token]], vocabulary: Vocabulary) -> TokenIds:
    for token in (token for row in rows for token in row):
        if token.features:
            msg = f"'{token}' has features, and there is no merge yet that can use them"
            raise ValueError(msg)
    return TokenIds(
        keys=torch.tensor([[vocabulary.key(token) for token in row] for row in rows]),
        values=torch.tensor([[vocabulary.value(token) for token in row] for row in rows]),
    )
