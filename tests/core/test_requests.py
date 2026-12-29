"""Tests of inputs, requests and examples."""

import pytest

from caspr.core.requests import (
    END,
    Distance,
    Example,
    Input,
    NewText,
    PlacedToken,
    Rank,
    Ranked,
    Request,
    Target,
    compare,
)
from caspr.core.tokens import Token

A, B, C = (Token(letter=name) for name in "abc")
TASK = Token(task="first_letter")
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
    with pytest.raises(ValueError, match="at least one token on a segment"):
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


@pytest.mark.spec("REQUEST-11", "REQUEST-12")
def test_a_new_text_comes_after_the_input() -> None:
    """What is written belongs to the request, and the input stays as it was."""
    new = NewText(input=INPUT, task=TASK, candidates=(A, B, END))
    asked = new.ask(1, [new.put(0, B)])
    assert (asked.input, asked.task) == (INPUT, PlacedToken(token=TASK, segment=1, start=1, end=2))
    assert asked.written == (PlacedToken(token=B, segment=1, start=0, end=1),)
    assert list(asked.tokens()) == [A, B, TASK, A, B, END, B]
    example = Example.single(request=asked, answer=END)
    assert example.requests() == (asked,)
    assert list(example.tokens()) == list(asked.tokens())
    with pytest.raises(ValueError, match="the character at 0 is written already"):
        new.ask(0, asked.written)


@pytest.mark.spec("REQUEST-5")
def test_the_answer_is_one_of_the_candidates() -> None:
    """A wrong answer in the data shows up here, not as a strange loss."""
    assert Example.single(request=request_with(A, B), answer=A).answers() == [A]
    with pytest.raises(ValueError, match="'letter:c' is not one of the candidates"):
        Example.single(request=request_with(A, B), answer=C)


@pytest.mark.spec("REQUEST-6")
def test_a_request_lists_all_its_tokens() -> None:
    """Input, task and candidates all need a place in the vocabulary."""
    assert list(request_with(B, C).tokens()) == [A, B, TASK, B, C]


def on(*, start: int = 0, segment: int | None = None, name: str = "topic") -> PlacedToken:
    """A task at one place."""
    return PlacedToken(token=Token(task=name), segment=segment, start=start, end=start + 1)


def compared(*targets: Target) -> list[str]:
    """Every comparison on one line, with the number of the target and the name of the candidate."""

    def name(one: Distance) -> str:
        return f"{one.target} {targets[one.target].candidates[one.candidate].value}"

    return [f"{name(near)} < {name(far)}" for near, far in compare(Example(input=INPUT, targets=targets))]


@pytest.mark.spec("REQUEST-7")
def test_every_segment_counts_for_itself() -> None:
    """A segment without any token is empty, and what is on the whole input doesn't make it longer."""
    placed = [(0, 0, 3), (2, 0, 1), (2, 1, 5), (None, 0, 8)]
    tokens = tuple(PlacedToken(token=A, segment=segment, start=start, end=end) for segment, start, end in placed)
    assert Input(tokens=tokens).segment_lengths == (3, 0, 5)
    assert Input(tokens=tokens).length == 8
    with pytest.raises(ValueError, match="on segment -1"):
        PlacedToken(token=A, segment=-1, start=0, end=1)
    with pytest.raises(ValueError, match="on the whole input from 2 to 2"):
        PlacedToken(token=A, segment=None, start=2, end=2)


@pytest.mark.spec("REQUEST-8")
def test_the_right_answer_is_nearer_than_all_others() -> None:
    """The others are not compared with each other."""
    choice = Target(task=on(), candidates=(A, B, C), right=Ranked(answer=B))
    assert compared(choice) == ["0 b < 0 a", "0 b < 0 c"]


@pytest.mark.spec("REQUEST-8")
def test_a_ranked_answer_compares_group_by_group() -> None:
    """Those that are not named come last."""
    one, two, three, four, five = stars = tuple(Token(stars=str(number)) for number in range(1, 6))
    right = Ranked(answer=four, then=((three, five), (two,)))
    assert compared(Target(task=on(), candidates=stars, right=right)) == [
        *("0 4 < 0 3", "0 4 < 0 5", "0 4 < 0 2", "0 4 < 0 1"),
        *("0 3 < 0 2", "0 5 < 0 2", "0 3 < 0 1", "0 5 < 0 1"),
        "0 2 < 0 1",
    ]
    assert one in stars


@pytest.mark.spec("REQUEST-9")
def test_ranks_are_compared_at_both_ends() -> None:
    """The better one is nearer to the high end, and the worse one to the low end. Equal ranks say nothing."""
    ends = (Token(quality="bad"), Token(quality="good"))
    better, worse, equal = (
        Target(task=on(segment=place, name="quality"), candidates=ends, right=Rank(rank))
        for place, rank in enumerate((7, 2, 2))
    )
    assert compared(better, worse) == ["0 good < 1 good", "1 bad < 0 bad"]
    assert len(compared(better, worse, equal)) == 4
    assert compared(worse, equal) == []


@pytest.mark.spec("REQUEST-9")
def test_ranks_of_different_tasks_have_nothing_to_do_with_each_other() -> None:
    """A task with a choice in between doesn't matter either."""
    ends = (Token(degree="low"), Token(degree="high"))
    quality, length = (
        Target(task=on(name=name), candidates=ends, right=Rank(rank)) for name, rank in (("quality", 1), ("length", 2))
    )
    choice = Target(task=on(), candidates=(A, B), right=Ranked(answer=A))
    assert compared(quality, choice, length) == ["1 a < 1 b"]


@pytest.mark.spec("REQUEST-5")
@pytest.mark.parametrize(
    ("right", "problem"),
    [
        (Ranked(answer=A, then=((B, A),)), "ranked twice"),
        (Ranked(answer=A, then=((Token(letter="d"),),)), "'letter:d' is not one of the candidates"),
        (Rank(1), "needs a low and a high end, got 3 tokens"),
    ],
)
def test_a_target_that_makes_no_sense_is_refused(right: Ranked | Rank, problem: str) -> None:
    """When it is made, and not when it is used."""
    with pytest.raises(ValueError, match=problem):
        Target(task=on(), candidates=(A, B, C), right=right)


@pytest.mark.spec("REQUEST-10")
def test_one_input_can_have_many_targets() -> None:
    """The requests share the input, and don't tell the answers."""
    choice = Target(task=on(), candidates=(A, B), right=Ranked(answer=A))
    rank = Target(task=on(segment=0), candidates=(B, C), right=Rank(1))
    example = Example(input=INPUT, targets=(choice, rank))
    assert [request.candidates for request in example.requests()] == [(A, B), (B, C)]
    assert all(request.input is INPUT for request in example.requests())
    assert example.answers() == [A]
    assert list(example.tokens()) == [A, B, Token(task="topic"), A, B, Token(task="topic"), B, C]
    with pytest.raises(ValueError, match="at least one target"):
        Example(input=INPUT, targets=())
