"""Tests of turning requests into tensors."""

from collections.abc import Iterator
from dataclasses import fields, is_dataclass

import pytest
import torch
from torch import Tensor

from caspr.core.requests import Input, NewText, PlacedToken, Request
from caspr.core.tokens import Feature, Token, Weighted
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import make_batch, token_ids

A, B, C = (Token(letter=name) for name in "abc")
TASK = Token(task="first_letter")


def request_for(text: str, *candidates: Token) -> Request:
    """Build an input of characters only, with the task on all of it."""
    characters = [Token(character=character) for character in text]
    placed = tuple(PlacedToken(token=token, start=i, end=i + 1) for i, token in enumerate(characters))
    task = PlacedToken(token=TASK, start=0, end=len(text))
    return Request(input=Input(tokens=placed), task=task, candidates=candidates)


def vocabulary_of(*requests: Request) -> Vocabulary:
    """Collect all symbols of these requests."""
    return Vocabulary.of(token for request in requests for token in request.tokens())


def test_short_inputs_are_filled_up_and_marked() -> None:
    """The real places stay as they were, and the rest is absent."""
    requests = [request_for("abc", A, B), request_for("a", A, B)]
    batch = make_batch(requests, vocabulary_of(*requests))
    assert batch.input_places.present.tolist() == [[True, True, True], [True, False, False]]
    assert batch.input_places.starts[0].tolist() == [0, 1, 2]
    assert batch.input_places.ends[0].tolist() == [1, 2, 3]
    assert batch.asked.task_places.ends.tolist() == [[3], [1]]


def test_requests_with_other_candidates_share_a_batch() -> None:
    """Every candidate is there once, and only allowed for who asked for it."""
    requests = [request_for("a", A, B), request_for("b", C, B)]
    batch = make_batch(requests, vocabulary_of(*requests))
    assert batch.asked.candidate_tokens == (A, B, C)
    assert batch.asked.allowed.tolist() == [[True, True, False], [False, True, True]]


def feature(role: str, token: Token, *, polarity: float = 1.0, weight: float = 1.0) -> Weighted:
    """Write a feature on one line."""
    return Weighted(Feature(role=Token(role=role), token=token, polarity=polarity), weight)


def test_features_are_passed_on_in_groups() -> None:
    """One group of two, one of one, and the feature of a feature. Same key but another role is another group."""
    family = Token(family="germanic", features=feature("part_of", Token(family="indo_european")))
    german, english = Token(language="german"), Token(language="english")
    dutch = Token(
        language="dutch",
        features=[
            feature("similar_to", german, weight=0.8),
            feature("has_property", family),
            feature("similar_to", english, weight=0.5, polarity=-0.3),
            feature("borrows_from", english),
        ],
    )
    request = request_for("a", dutch, B)
    vocabulary = vocabulary_of(request)
    ids = make_batch([request], vocabulary).asked.candidates
    table = list(zip(ids.keys.tolist(), ids.values.tolist(), strict=True))

    def symbols(token: Token) -> tuple[int, int]:
        return vocabulary.key(token), vocabulary.value(token)

    def described(group: int) -> tuple[tuple[int, int], int, int]:
        features = ids.features
        return table[features.group_owners[group]], int(features.group_roles[group]), int(features.group_keys[group])

    found = {
        (*described(group), table[token], round(polarity, 3), round(weight, 3))
        for group, token, polarity, weight in zip(
            ids.features.groups.tolist(),
            ids.features.tokens.tolist(),
            ids.features.polarities.tolist(),
            ids.features.weights.tolist(),
            strict=True,
        )
    }
    assert found == {
        (symbols(owner), vocabulary.value(f.role), vocabulary.key(f.token), symbols(f.token), f.polarity, weight)
        for owner in (dutch, family)
        for f, weight in owner.features
    }
    assert len(ids.features.group_owners) == 4


def test_a_repeated_token_is_listed_once() -> None:
    """A text repeats its letters all the time, and merging each of them again would be a waste."""
    requests = [request_for("abba", A, B), request_for("b", A, B)]
    ids = make_batch(requests, vocabulary_of(*requests)).inputs
    assert len(ids.keys) == 2
    first, second = ids.where[0, 0], ids.where[0, 1]
    assert ids.where[0].tolist() == [first, second, second, first]
    assert ids.where[1, 0] == second


def test_a_group_without_any_weight_is_refused() -> None:
    """Its average would be zero divided by zero. One weight above zero is enough."""
    nothing, something = feature("similar_to", B, weight=0.0), feature("similar_to", C)
    fine = request_for("a", Token(letter="a", features=[nothing, something]), B)
    make_batch([fine], vocabulary_of(fine))
    request = request_for("a", Token(letter="a", features=nothing), B)
    with pytest.raises(
        ValueError, match="'letter:a' has role:similar_to letter features, and all of them have weight 0"
    ):
        make_batch([request], vocabulary_of(request))


def tensors_in(thing: object) -> Iterator[Tensor]:
    """Every tensor in a dataclass, at any depth."""
    if isinstance(thing, Tensor):
        yield thing
    elif is_dataclass(thing):
        for field in fields(thing):
            yield from tensors_in(getattr(thing, field.name))


def test_every_tensor_moves_along() -> None:
    """The "meta" device stands in for a graphics card. One tensor left behind would stop training there."""
    requests = [request_for("ab", A, B)]
    batch = make_batch(requests, vocabulary_of(*requests))
    before, after = list(tensors_in(batch)), list(tensors_in(batch.to(torch.device("meta"))))
    assert len(before) > 20
    assert [tensor.shape for tensor in before] == [tensor.shape for tensor in after]
    assert {tensor.device.type for tensor in after} == {"meta"}


def test_whole_numbers_can_be_a_weight_and_a_polarity() -> None:
    """Someone who writes 1 means 1.0. Whole numbers alone would give a tensor that can't be multiplied."""
    token = Token(letter="a").similar_to(letter="b", weight=2, polarity=-1)
    features = token_ids([[token]], Vocabulary.of([token])).features
    assert features.weights.dtype == features.polarities.dtype == torch.float32


def on_segments(texts: tuple[str, ...], *tasks: tuple[int | None, int, int]) -> list[Request]:
    """Requests about the same input, one per place."""
    tokens = tuple(
        PlacedToken(token=Token(character=character), segment=number, start=i, end=i + 1)
        for number, text in enumerate(texts)
        for i, character in enumerate(text)
    )
    both = Input(tokens=tokens)
    places = [PlacedToken(token=TASK, segment=segment, start=start, end=end) for segment, start, end in tasks]
    return [Request(input=both, task=place, candidates=(A, B)) for place in places]


@pytest.mark.spec("MODEL-6")
def test_requests_about_one_input_share_a_row() -> None:
    """So that it is read once. Every request knows its row and its place in it."""
    asked = on_segments(("ab", "c"), (None, 0, 3), (1, 0, 1))
    other = request_for("abc", A, B)
    batch = make_batch([asked[0], other, asked[1]], vocabulary_of(*asked, other))
    assert batch.inputs.where.shape == (2, 3)
    assert (batch.asked.rows.tolist(), batch.asked.columns.tolist()) == ([0, 1, 0], [0, 0, 1])
    assert batch.asked.task_places.present.tolist() == [[True, True], [True, False]]


def test_places_say_which_segment_they_are_in() -> None:
    """With the characters before that segment. A task on everything has none, and a new segment comes at the end."""
    asked = on_segments(("ab", "cde"), (None, 0, 5), (1, 0, 3), (2, 0, 1))
    batch = make_batch(asked, vocabulary_of(*asked))
    assert batch.input_places.segments.tolist() == [[0, 0, 1, 1, 1]]
    assert batch.input_places.starts.tolist() == [[0, 1, 0, 1, 2]]
    assert batch.input_places.offsets.tolist() == [[0, 0, 2, 2, 2]]
    assert batch.asked.task_places.segments.tolist() == [[-1, 1, 2]]
    assert batch.asked.task_places.offsets.tolist() == [[0, 2, 5]]


def test_what_is_written_is_there_once() -> None:
    """Every task has its own view of it. The second text has nothing, which is filled up with something unseen."""
    first, second = (
        NewText(input=request_for(text, A, B).input, task=TASK, candidates=(A, B)) for text in ("abc", "ab")
    )
    a, b = first.put(0, A), first.put(1, B)
    asked = [first.ask(1, [a]), second.ask(0), first.ask(2, [a, b])]
    assert make_batch(asked[1:2], vocabulary_of(*asked)).asked.written is None
    written = make_batch(asked, vocabulary_of(*asked)).asked.written
    assert written is not None
    assert written.places.starts.tolist() == [[0, 1], [0, 0]]
    assert written.places.segments.tolist() == [[1, 1], [1, 1]]
    assert written.places.offsets[0].tolist() == [3, 3]
    assert written.seen.tolist() == [[[True, False], [True, True]], [[False, False], [False, False]]]
