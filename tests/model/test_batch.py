"""Tests of turning requests into tensors."""

import pytest

from caspr.core.requests import Input, PlacedToken, Request
from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import make_batch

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


@pytest.mark.spec("BATCH-1")
def test_short_inputs_are_filled_up_and_marked() -> None:
    """The real places stay as they were, and the rest is absent."""
    requests = [request_for("abc", A, B), request_for("a", A, B)]
    batch = make_batch(requests, vocabulary_of(*requests))
    assert batch.input_places.present.tolist() == [[True, True, True], [True, False, False]]
    assert batch.input_places.starts[0].tolist() == [0, 1, 2]
    assert batch.input_places.ends[0].tolist() == [1, 2, 3]
    assert batch.task_places.ends.tolist() == [[3], [1]]


@pytest.mark.spec("BATCH-2")
def test_requests_with_other_candidates_share_a_batch() -> None:
    """Every candidate is there once, and only allowed for who asked for it."""
    requests = [request_for("a", A, B), request_for("b", C, B)]
    batch = make_batch(requests, vocabulary_of(*requests))
    assert batch.candidate_tokens == (A, B, C)
    assert batch.allowed.tolist() == [[True, True, False], [False, True, True]]


@pytest.mark.spec("BATCH-3")
def test_a_token_with_features_is_refused() -> None:
    """Ignoring what was declared would make experiment A meaningless without anyone noticing."""
    vowel = Feature(role=Token.of("role:has_property"), token=Token.of("sound:vowel"))
    request = request_for("a", Token.of("letter:a", vowel), B)
    with pytest.raises(ValueError, match="'letter:a' has features"):
        make_batch([request], vocabulary_of(request))
