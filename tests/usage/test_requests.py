"""Asking something about a text. Shown in tutorial/requests.md."""

import pytest

# --8<-- [start:imports]
from caspr.core.requests import Example, Input, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.data.entailment import ENTAILMENT, entailment_request
from caspr.data.features import Declare
from caspr.data.segments import Segment, SegmentInput

# --8<-- [end:imports]


def test_place_tokens_by_hand() -> None:
    """An input is a list of tokens, each with a start and an end."""
    # --8<-- [start:by-hand]
    text = Input(
        tokens=(
            PlacedToken(token=Token.of("character:h"), start=0, end=1),
            PlacedToken(token=Token.of("character:i"), start=1, end=2),
            PlacedToken(token=Token.of("segment:greeting"), start=0, end=2),
        )
    )

    assert text.length == 2
    assert text == SegmentInput()([Segment(token=Token.of("segment:greeting"), text="hi")])
    # --8<-- [end:by-hand]


def test_build_an_input_from_a_text() -> None:
    """One token per character, and one that covers them all."""
    # --8<-- [start:segments]
    build = SegmentInput()
    text = build([Segment(token=Token.of("segment:greeting"), text="hi")])

    assert [(str(placed.token), placed.start, placed.end) for placed in text.tokens] == [
        ("character:h", 0, 1),
        ("character:i", 1, 2),
        ("segment:greeting", 0, 2),
    ]
    # --8<-- [end:segments]


def test_two_texts_in_one_input() -> None:
    """The second one goes on where the first one ends."""
    # --8<-- [start:two-texts]
    text = SegmentInput()(
        [
            Segment(token=Token.of("segment:premise"), text="a dog runs"),
            Segment(token=Token.of("segment:hypothesis"), text="an animal runs"),
        ]
    )

    premise, hypothesis = text.tokens[-2:]
    assert (premise.start, premise.end) == (0, 10)
    assert (hypothesis.start, hypothesis.end) == (10, 24)
    # --8<-- [end:two-texts]


def test_place_a_task_on_a_text() -> None:
    """A request is an input, a task and the candidates."""
    # --8<-- [start:request]
    text = SegmentInput()([Segment(token=Token.of("segment:review"), text="what a lovely film")])
    request = Request(
        input=text,
        task=PlacedToken(token=Token.of("task:sentiment"), start=0, end=text.length),
        candidates=(Token.of("sentiment:positive"), Token.of("sentiment:negative")),
    )
    # --8<-- [end:request]
    # --8<-- [start:example]
    example = Example(request=request, answer=Token.of("sentiment:positive"))
    # --8<-- [end:example]
    assert example.answer in request.candidates


def test_place_a_task_on_a_part_of_a_text() -> None:
    """The start and end say what the task is about."""
    # --8<-- [start:part]
    text = SegmentInput()([Segment(token=Token.of("segment:review"), text="nice film, bad sound")])
    about_the_sound = PlacedToken(token=Token.of("task:sentiment"), start=11, end=20)
    request = Request(
        input=text,
        task=about_the_sound,
        candidates=(Token.of("sentiment:positive"), Token.of("sentiment:negative")),
    )
    # --8<-- [end:part]
    asked = [placed.token.value for placed in request.input.tokens[about_the_sound.start : about_the_sound.end]]
    assert "".join(asked) == "bad sound"


def test_the_answer_has_to_be_a_candidate() -> None:
    """Otherwise no model could give it."""
    request = entailment_request("a dog runs", "an animal runs", build=SegmentInput())
    # --8<-- [start:mistake]
    with pytest.raises(ValueError, match="the answer 'relation:maybe' is not one of the candidates"):
        Example(request=request, answer=Token.of("relation:maybe"))
    # --8<-- [end:mistake]


def test_ask_for_entailment() -> None:
    """The library has this request already."""
    # --8<-- [start:entailment]
    request = entailment_request("a dog runs", "an animal runs", build=SegmentInput())
    example = Example(request=request, answer=ENTAILMENT)

    assert [str(token) for token in request.candidates] == [
        "relation:entailment",
        "relation:neutral",
        "relation:contradiction",
    ]
    # --8<-- [end:entailment]
    assert example.request == request


def test_declare_features_on_a_request() -> None:
    """Every token of the request gets what is known about it."""
    # --8<-- [start:declare]
    request = entailment_request("a dog runs", "an animal runs", build=SegmentInput())
    declared = Declare(levels=1).request(request)

    first_letter = declared.input.tokens[0].token
    assert str(first_letter) == "character:a"
    assert "sound:vowel" in [str(feature.token) for feature in first_letter.features]
    # --8<-- [end:declare]


def test_declare_nothing() -> None:
    """The same code, without features."""
    request = entailment_request("a dog runs", "an animal runs", build=SegmentInput())
    # --8<-- [start:declare-nothing]
    assert Declare(source=None, levels=0).request(request) == request
    # --8<-- [end:declare-nothing]


def test_the_answer_is_not_given_away() -> None:
    """What a task asks for disappears from the input."""
    # --8<-- [start:hidden]
    text = SegmentInput()([Segment(token=Token.of("segment:word"), text="é")])
    request = Request(
        input=text,
        task=PlacedToken(token=Token.of("task:sound"), start=0, end=1),
        candidates=(Token.of("sound:vowel"), Token.of("sound:consonant")),
    )
    declared = Declare(levels=1).request(request)

    known = [str(feature.token) for feature in declared.input.tokens[0].token.features]
    assert "accent:acute" in known
    assert "sound:vowel" not in known
    # --8<-- [end:hidden]
