"""Turns requests into tensors."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate

import torch
from torch import Tensor

from caspr.core.requests import Input, PlacedToken, Request
from caspr.core.tokens import Token, Weighted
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
    features: FeatureIds

    def to(self, device: torch.device) -> TokenIds:
        """Copy the tensors to a device."""
        return TokenIds(
            where=self.where.to(device),
            keys=self.keys.to(device),
            values=self.values.to(device),
            features=self.features.to(device),
        )


@dataclass(frozen=True, kw_only=True)
class Places:
    """Where tokens start and end in their segment, and which ones are really there. All of shape (rows, tokens).

    A token on the whole input has segment -1. The offset is how many characters come before the segment.
    """

    starts: Tensor
    ends: Tensor
    segments: Tensor
    offsets: Tensor
    present: Tensor

    def to(self, device: torch.device) -> Places:
        """Copy the tensors to a device."""
        return Places(
            starts=self.starts.to(device),
            ends=self.ends.to(device),
            segments=self.segments.to(device),
            offsets=self.offsets.to(device),
            present=self.present.to(device),
        )

    def rows(self, numbers: Sequence[int]) -> Places:
        """Take some of the rows, in this order."""
        return Places(
            starts=self.starts[numbers],
            ends=self.ends[numbers],
            segments=self.segments[numbers],
            offsets=self.offsets[numbers],
            present=self.present[numbers],
        )

    def followed_by(self, other: Places) -> Places:
        """Put more tokens after those of every row."""
        return Places(
            starts=torch.cat([self.starts, other.starts], dim=1),
            ends=torch.cat([self.ends, other.ends], dim=1),
            segments=torch.cat([self.segments, other.segments], dim=1),
            offsets=torch.cat([self.offsets, other.offsets], dim=1),
            present=torch.cat([self.present, other.present], dim=1),
        )


@dataclass(frozen=True, kw_only=True)
class Written:
    """The characters of new texts, of shape (rows, characters). `seen` has the shape (rows, tasks, characters)."""

    tokens: TokenIds
    places: Places
    seen: Tensor

    def to(self, device: torch.device) -> Written:
        """Copy the tensors to a device."""
        return Written(tokens=self.tokens.to(device), places=self.places.to(device), seen=self.seen.to(device))


@dataclass(frozen=True, kw_only=True)
class Asked:
    """What is asked about the inputs of a batch, with one list of candidates for all of it.

    Every input has a row. `rows` and `columns` say where each request is.
    """

    tasks: TokenIds
    task_places: Places
    rows: Tensor
    columns: Tensor
    written: Written | None  # None if nothing is, which is most of the time
    candidates: TokenIds
    allowed: Tensor
    candidate_tokens: tuple[Token, ...]

    def to(self, device: torch.device) -> Asked:
        """Copy the tensors to a device."""
        return Asked(
            tasks=self.tasks.to(device),
            task_places=self.task_places.to(device),
            rows=self.rows.to(device),
            columns=self.columns.to(device),
            written=None if self.written is None else self.written.to(device),
            candidates=self.candidates.to(device),
            allowed=self.allowed.to(device),
            candidate_tokens=self.candidate_tokens,
        )


@dataclass(frozen=True, kw_only=True)
class Batch:
    """Requests as tensors. Requests about the same input share a row, so that it is read once."""

    inputs: TokenIds
    input_places: Places
    asked: Asked

    def to(self, device: torch.device) -> Batch:
        """Copy the tensors to a device."""
        return Batch(
            inputs=self.inputs.to(device), input_places=self.input_places.to(device), asked=self.asked.to(device)
        )


def make_batch(requests: Sequence[Request], vocabulary: Vocabulary) -> Batch:
    """Put requests in one batch, also if their lengths and candidates differ."""
    inputs, places = make_inputs(inputs_of(requests), vocabulary)
    return Batch(inputs=inputs, input_places=places, asked=make_asked(requests, vocabulary))


def inputs_of(requests: Iterable[Request]) -> list[Input]:
    """Return every input once, in the order in which they come. That is the order of the rows."""
    # By identity: comparing whole inputs takes longer than reading one twice
    return list({id(request.input): request.input for request in requests}.values())


def make_inputs(inputs: Sequence[Input], vocabulary: Vocabulary) -> tuple[TokenIds, Places]:
    """Turn inputs into what the encoder reads."""
    return _placed([one.tokens for one in inputs], [_offsets(one) for one in inputs], vocabulary)


def make_asked(requests: Sequence[Request], vocabulary: Vocabulary) -> Asked:
    """Turn everything but the inputs into tensors."""
    inputs = inputs_of(requests)
    rows = {id(one): row for row, one in enumerate(inputs)}
    asked: list[list[Request]] = [[] for _ in rows]
    where: list[tuple[int, int]] = []
    for request in requests:
        row = rows[id(request.input)]
        where.append((row, len(asked[row])))
        asked[row].append(request)
    offsets = [_offsets(one) for one in inputs]
    tasks, places = _placed([[request.task for request in own] for own in asked], offsets, vocabulary)
    candidates = tuple(dict.fromkeys(token for request in requests for token in request.candidates))
    allowed = [frozenset(request.candidates) for request in requests]
    return Asked(
        tasks=tasks,
        task_places=places,
        rows=_numbers(row for row, _ in where),
        columns=_numbers(column for _, column in where),
        written=_written(asked, offsets, vocabulary),
        candidates=token_ids([candidates], vocabulary),
        allowed=torch.tensor([[token in own for token in candidates] for own in allowed]),
        candidate_tokens=candidates,
    )


def _written(
    asked: Sequence[Sequence[Request]], offsets: Sequence[Sequence[int]], vocabulary: Vocabulary
) -> Written | None:
    """Collect what is written about every input, each character once, and mark which task sees it."""
    rows = [{id(one): one for request in own for one in request.written} for own in asked]
    longest = max(map(len, rows))
    if not longest:
        return None
    seen = torch.zeros(len(rows), max(map(len, asked)), longest, dtype=torch.bool)
    for row, (own, written) in enumerate(zip(asked, rows, strict=True)):
        columns = {name: column for column, name in enumerate(written)}
        for task, request in enumerate(own):
            seen[row, task, [columns[id(one)] for one in request.written]] = True
    some = next(one for written in rows for one in written.values())
    # A text without any written character gets one that no task sees
    tokens, places = _placed([list(written.values()) or [some] for written in rows], offsets, vocabulary)
    return Written(tokens=tokens, places=places, seen=seen)


def _placed(
    rows: Sequence[Sequence[PlacedToken]], offsets: Sequence[Sequence[int]], vocabulary: Vocabulary
) -> tuple[TokenIds, Places]:
    """Fill up short rows by repeating their first token, marked as absent."""
    longest = max(len(row) for row in rows)
    full = [[*row, *[row[0]] * (longest - len(row))] for row in rows]
    places = Places(
        starts=torch.tensor([[placed.start for placed in row] for row in full]),
        ends=torch.tensor([[placed.end for placed in row] for row in full]),
        segments=torch.tensor([[-1 if placed.segment is None else placed.segment for placed in row] for row in full]),
        offsets=torch.tensor(
            [[_offset(placed, own) for placed in row] for row, own in zip(full, offsets, strict=True)]
        ),
        present=torch.tensor([[position < len(row) for position in range(longest)] for row in rows]),
    )
    return token_ids([[placed.token for placed in row] for row in full], vocabulary), places


def _offsets(text: Input) -> list[int]:
    return list(accumulate(text.segment_lengths, initial=0))


def _offset(placed: PlacedToken, offsets: Sequence[int]) -> int:
    """Count the characters before a segment. One that has no characters yet comes right after the last."""
    return 0 if placed.segment is None else offsets[min(placed.segment, len(offsets) - 1)]


def token_ids(rows: Sequence[Sequence[Token]], vocabulary: Vocabulary) -> TokenIds:
    """Look up the numbers of tokens and of everything their features point to. All rows are equally long."""
    table = _with_features(token for row in rows for token in row)
    return TokenIds(
        where=torch.tensor([[table[token] for token in row] for row in rows]),
        keys=_numbers(vocabulary.key(token) for token in table),
        values=_numbers(vocabulary.value(token) for token in table),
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
            waiting.extend(feature.token for feature, _ in token.features)
    return table


def _feature_ids(table: Mapping[Token, int], vocabulary: Vocabulary) -> FeatureIds:
    """Group the features of every token by role and key."""
    groups: dict[tuple[Token, int, int], list[Weighted]] = {}
    for token in table:
        for one in token.features:
            group = (token, vocabulary.value(one.feature.role), vocabulary.key(one.feature.token))
            groups.setdefault(group, []).append(one)
    for (token, _, _), members in groups.items():
        if not any(weight for _, weight in members):
            first = members[0].feature
            msg = f"'{token}' has {first.role} {first.token.key} features, and all of them have weight 0"
            raise ValueError(msg)
    features = [(number, *one) for number, members in enumerate(groups.values()) for one in members]
    return FeatureIds(
        tokens=_numbers(table[feature.token] for _, feature, _ in features),
        polarities=torch.tensor([float(feature.polarity) for _, feature, _ in features]),
        weights=torch.tensor([float(weight) for _, _, weight in features]),
        groups=_numbers(number for number, _, _ in features),
        group_owners=_numbers(table[token] for token, _, _ in groups),
        group_roles=_numbers(role for _, role, _ in groups),
        group_keys=_numbers(key for _, _, key in groups),
        depth=max(map(_depth, table)),
    )


def _depth(token: Token) -> int:
    """Count how many features one can follow, one after another."""
    return max((1 + _depth(feature.token) for feature, _ in token.features), default=0)


def _numbers(numbers: Iterable[int]) -> Tensor:
    """Whole numbers, also if there are none."""
    return torch.tensor(list(numbers), dtype=torch.long)
