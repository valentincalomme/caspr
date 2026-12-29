"""What the model gets: an input, tasks placed on it, and the candidates. And what its answers should be.

Spec: specs/core/requests.md
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, permutations, product
from typing import NamedTuple, Self

from caspr.core.tokens import Token

END = Token(boundary="end")  # the answer when a new text is complete


@dataclass(frozen=True, kw_only=True)
class PlacedToken:
    """A token that covers a stretch of one segment, or the whole input. The end is exclusive.

    Every segment has its own positions, starting at 0. Without a segment, the token covers all segments, from 0 to the
    length of the input.
    """

    token: Token
    segment: int | None = 0
    start: int
    end: int

    def __post_init__(self) -> None:
        """Refuse a stretch that is empty or starts before the text."""
        if not 0 <= self.start < self.end or (self.segment is not None and self.segment < 0):
            where = "the whole input" if self.segment is None else f"segment {self.segment}"
            msg = f"'{self.token}' can't be placed on {where} from {self.start} to {self.end}"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class Input:
    """Everything the encoder reads: characters, and what is said about stretches of them."""

    tokens: tuple[PlacedToken, ...]

    def __post_init__(self) -> None:
        """Refuse an input without tokens in a segment."""
        if all(placed.segment is None for placed in self.tokens):
            msg = "an input needs at least one token on a segment"
            raise ValueError(msg)

    @property
    def segment_lengths(self) -> tuple[int, ...]:
        """Where the last stretch of every segment ends. A number that no token has is an empty segment."""
        ends: dict[int, int] = {}
        for placed in self.tokens:
            if placed.segment is not None:
                ends[placed.segment] = max(placed.end, ends.get(placed.segment, 0))
        return tuple(ends.get(number, 0) for number in range(max(ends) + 1))

    @property
    def length(self) -> int:
        """The length of all segments together."""
        return sum(self.segment_lengths)


@dataclass(frozen=True, kw_only=True)
class Request:
    """A task placed on an input, with the candidates to choose from.

    `written` holds the characters of a new text that are there already. They are not a part of the input.
    """

    input: Input
    task: PlacedToken
    candidates: tuple[Token, ...]
    written: tuple[PlacedToken, ...] = ()

    def __post_init__(self) -> None:
        """Refuse candidates that leave nothing to choose."""
        _refuse_no_choice(self.candidates)

    def tokens(self) -> Iterator[Token]:
        """Every token in the input, the task and the candidates, and those that are written already."""
        yield from (placed.token for placed in self.input.tokens)
        yield self.task.token
        yield from self.candidates
        yield from (placed.token for placed in self.written)


class Blank(NamedTuple):
    """One character of a new text that is asked for, and the places that can be seen while it is chosen."""

    place: int
    seen: Sequence[int]


@dataclass(frozen=True, kw_only=True)
class NewText:
    """A text that has to be written about an input. The candidates are all characters, and the end."""

    input: Input
    task: Token
    candidates: tuple[Token, ...]

    def put(self, place: int, token: Token) -> PlacedToken:
        """Write one character, or the end. The new text is a segment after the last one, and starts at 0."""
        return PlacedToken(token=token, segment=len(self.input.segment_lengths), start=place, end=place + 1)

    def ask(self, place: int, written: Sequence[PlacedToken] = ()) -> Request:
        """Ask for one character, next to others that are written already."""
        if any(one.start == place for one in written):
            msg = f"the character at {place} is written already, so asking for it would give the answer"
            raise ValueError(msg)
        task = self.put(place, self.task)
        return Request(input=self.input, task=task, candidates=self.candidates, written=tuple(written))


@dataclass(frozen=True, kw_only=True)
class Ranked:
    """The right answer, and then the ones that come next, nearest first. Those in one group are not compared.

    Candidates that are not named come last.
    """

    answer: Token
    then: tuple[tuple[Token, ...], ...] = ()


@dataclass(frozen=True)
class Rank:
    """A number that only means before or after others. Of the two candidates, the second one is the high end."""

    value: int


@dataclass(frozen=True, kw_only=True)
class Target:
    """What one task on an input should give. Only this target sees what is `written` already of a new text."""

    task: PlacedToken
    candidates: tuple[Token, ...]
    right: Ranked | Rank
    written: tuple[PlacedToken, ...] = ()

    def __post_init__(self) -> None:
        """Refuse an answer that can't be chosen."""
        _refuse_no_choice(self.candidates)
        if isinstance(self.right, Rank):
            if len(self.candidates) > 2:  # noqa: PLR2004, a low and a high end
                msg = f"'{self.task.token}' ranks, so it needs a low and a high end, got {len(self.candidates)} tokens"
                raise ValueError(msg)
            return
        named = [self.right.answer, *(token for group in self.right.then for token in group)]
        for token in named:
            if token not in self.candidates:
                msg = f"the answer '{token}' is not one of the candidates"
                raise ValueError(msg)
        if len(set(named)) < len(named):
            msg = f"an answer is ranked twice: {[str(token) for token in named]}"
            raise ValueError(msg)

    @classmethod
    def of(cls, request: Request, answer: Token) -> Self:
        """Say what the right answer to this request is."""
        return cls(
            task=request.task, candidates=request.candidates, right=Ranked(answer=answer), written=request.written
        )


@dataclass(frozen=True, kw_only=True)
class Example:
    """An input with everything that is asked about it, and what the answers should be."""

    input: Input
    targets: tuple[Target, ...]

    def __post_init__(self) -> None:
        """Refuse an example that asks nothing."""
        if not self.targets:
            msg = "an example needs at least one target"
            raise ValueError(msg)

    @classmethod
    def single(cls, *, request: Request, answer: Token) -> Self:
        """Make an example of one request with its right answer."""
        return cls(input=request.input, targets=(Target.of(request, answer),))

    def requests(self) -> tuple[Request, ...]:
        """Return what the model is asked, one request per target. The answers are not in it."""
        return tuple(
            Request(input=self.input, task=target.task, candidates=target.candidates, written=target.written)
            for target in self.targets
        )

    def answers(self) -> list[Token]:
        """Return the right answers, in the order of the targets. A rank has none."""
        return [target.right.answer for target in self.targets if isinstance(target.right, Ranked)]

    def tokens(self) -> Iterator[Token]:
        """Every token in the input, the tasks and the candidates, and those that are written already."""
        yield from (placed.token for placed in self.input.tokens)
        for target in self.targets:
            yield target.task.token
            yield from target.candidates
            yield from (placed.token for placed in target.written)


class Distance(NamedTuple):
    """From the projection of a target to one of its candidates. Both are positions in the example."""

    target: int
    candidate: int


class Comparison(NamedTuple):
    """What has to hold: the first distance is smaller than the second."""

    nearer: Distance
    farther: Distance


def compare(example: Example) -> Iterator[Comparison]:
    """Write everything that an example says as comparisons.

    - Of a ranked answer, every candidate has to be nearer than those in all later groups.
    - Of two ranks of the same task, the higher one has to be nearer to the high end, and the lower one to the low end.
    """
    ranks: list[tuple[int, Target, Rank]] = []
    for number, target in enumerate(example.targets):
        if isinstance(target.right, Rank):
            ranks.append((number, target, target.right))
            continue
        for nearer, farther in combinations(_groups(target.candidates, target.right), 2):
            for near, far in product(nearer, farther):
                yield Comparison(Distance(number, near), Distance(number, far))
    for (one, lower, low), (other, higher, high) in permutations(ranks, 2):
        same = (lower.task.token, lower.candidates) == (higher.task.token, higher.candidates)
        if same and low.value < high.value:
            yield Comparison(Distance(other, 1), Distance(one, 1))
            yield Comparison(Distance(one, 0), Distance(other, 0))


def _refuse_no_choice(candidates: tuple[Token, ...]) -> None:
    different = len(set(candidates))
    if different <= 1 or different < len(candidates):
        msg = f"a request needs at least two different candidates, got {[str(c) for c in candidates]}"
        raise ValueError(msg)


def _groups(candidates: tuple[Token, ...], right: Ranked) -> list[list[int]]:
    """Divide the positions of all candidates over groups, nearest first."""
    places = {candidate: place for place, candidate in enumerate(candidates)}
    named = [[places.pop(token) for token in group] for group in ((right.answer,), *right.then)]
    return [*named, list(places.values())]
