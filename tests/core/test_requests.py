"""Tests of inputs, requests and examples."""

import pytest

from caspr.core.requests import Example, Input, PlacedToken, Request
from caspr.core.tokens import Token

A, B, C = (Token.of(f"letter:{name}") for name in "abc")
TASK = Token.of("task:first_letter")
INPUT = Input(tokens=(PlacedToken(token=A, start=0, end=5), PlacedToken(token=B, start=1, end=2)))


def request_with(*candidates: Token) -> Request:
    """Place the task on the whole input."""
    return Request(input=INPUT, task=PlacedToken(token=TASK, start=0, end=5), candidates=candidates)


@pytest.mark.spec("REQUEST-1")
@pytest.mark.parametrize(("start", "end"), [(-1, 2), (2, 2), (3, 2)])
def test_a_token_covers_at_least_one_position(start: int, end: int) -> None:
    """Without a length, two placeholders next to each other would have no order. Thesis: 3.3.3."""
    with pytest.raises(ValueError, match="can't be placed"):
        PlacedToken(token=A, start=start, end=end)


@pytest.mark.spec("REQUEST-2")
def test_an_input_is_as_long_as_its_furthest_end() -> None:
    """The last token in the list doesn't have to be the one that ends last."""
    assert INPUT.length == 5


@pytest.mark.spec("REQUEST-2")
def test_an_empty_input_is_refused() -> None:
    """There would be nothing to read."""
    with pytest.raises(ValueError, match="at least one token"):
        Input(tokens=())


@pytest.mark.spec("REQUEST-3")
@pytest.mark.parametrize("candidates", [(), (A,), (A, A), (A, B, A)])
def test_a_request_needs_different_candidates(candidates: tuple[Token, ...]) -> None:
    """With one candidate, or the same one twice, there is nothing to choose."""
    with pytest.raises(ValueError, match="two different candidates"):
        request_with(*candidates)


@pytest.mark.spec("REQUEST-4")
def test_a_task_can_be_placed_after_the_input() -> None:
    """That is where the next character will come. Thesis: 3.4.3."""
    task = PlacedToken(token=TASK, start=5, end=6)
    assert Request(input=INPUT, task=task, candidates=(A, B)).task.start == INPUT.length


@pytest.mark.spec("REQUEST-5")
def test_the_answer_is_one_of_the_candidates() -> None:
    """A wrong answer in the data shows up here, not as a strange loss."""
    assert Example(request=request_with(A, B), answer=A).answer == A
    with pytest.raises(ValueError, match="'letter:c' is not one of the candidates"):
        Example(request=request_with(A, B), answer=C)


@pytest.mark.spec("REQUEST-6")
def test_a_request_lists_all_its_tokens() -> None:
    """Input, task and candidates all need a place in the vocabulary."""
    assert list(request_with(B, C).tokens()) == [A, B, TASK, B, C]
