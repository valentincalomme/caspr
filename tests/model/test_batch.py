"""Tests of turning requests into tensors."""

from collections.abc import Iterator
from dataclasses import fields, is_dataclass

import pytest
import torch
from torch import Tensor

from caspr.core.requests import Input, PlacedToken, Request
from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import make_batch, with_unknown_values

A, B, C = (Token.of(f"letter:{name}") for name in "abc")
TASK = Token.of("task:first_letter")


def request_for(text: str, *candidates: Token) -> Request:
    """Build an input of characters only, with the task on all of it."""
    characters = [Token(key="character", value=character) for character in text]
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
    assert batch.task_places.ends.tolist() == [[3], [1]]


@pytest.mark.spec("FIT-15")
def test_values_can_be_made_unknown() -> None:
    """Only those of the inputs. A letter is unknown in every place, and about as many as was asked."""
    text = "".join(map(chr, range(0x4E00, 0x4E00 + 2000)))
    request = request_for(text + text[:10], A, B)
    vocabulary = vocabulary_of(request)
    batch = make_batch([request], vocabulary)
    torch.manual_seed(0)
    hidden = with_unknown_values(batch, share=0.1, unknown=vocabulary.unknown)
    values = hidden.inputs.values[hidden.inputs.where][0]
    assert 150 < (values == vocabulary.unknown).sum() < 250
    assert torch.equal(values[:10], values[-10:])
    assert torch.equal(hidden.inputs.keys, batch.inputs.keys)
    assert hidden.tasks is batch.tasks
    assert hidden.candidates is batch.candidates


def test_requests_with_other_candidates_share_a_batch() -> None:
    """Every candidate is there once, and only allowed for who asked for it."""
    requests = [request_for("a", A, B), request_for("b", C, B)]
    batch = make_batch(requests, vocabulary_of(*requests))
    assert batch.candidate_tokens == (A, B, C)
    assert batch.allowed.tolist() == [[True, True, False], [False, True, True]]


def feature(role: str, token: Token, *, polarity: float = 1.0, weight: float = 1.0) -> Feature:
    """Write a feature on one line."""
    return Feature(role=Token.of(f"role:{role}"), token=token, polarity=polarity, weight=weight)


def test_features_are_passed_on_in_groups() -> None:
    """One group of two, one of one, and the feature of a feature. Same key but another role is another group."""
    family = Token.of("family:germanic", feature("part_of", Token.of("family:indo_european")))
    german, english = Token.of("language:german"), Token.of("language:english")
    dutch = Token.of(
        "language:dutch",
        feature("similar_to", german, weight=0.8),
        feature("has_property", family),
        feature("similar_to", english, weight=0.5, polarity=-0.3),
        feature("borrows_from", english),
    )
    request = request_for("a", dutch, B)
    vocabulary = vocabulary_of(request)
    ids = make_batch([request], vocabulary).candidates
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
        (symbols(owner), vocabulary.value(f.role), vocabulary.key(f.token), symbols(f.token), f.polarity, f.weight)
        for owner in (dutch, family)
        for f in owner.features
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
    fine = request_for("a", Token.of("letter:a", nothing, something), B)
    make_batch([fine], vocabulary_of(fine))
    request = request_for("a", Token.of("letter:a", nothing), B)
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
