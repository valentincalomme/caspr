"""Tests of building an input from segments."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.core.tokens import Token
from caspr.data.segments import LastSegmentInput, SegmentInput, Shown

PREMISE, HYPOTHESIS = Token(segment="premise"), Token(segment="hypothesis")


@pytest.mark.spec("SEGMENTS-1", "SEGMENTS-2", "SEGMENTS-3")
def test_a_small_input_is_exactly_this() -> None:
    """The whole result written out, for two very short texts."""
    built = SegmentInput()([Shown(token=PREMISE, text="ab"), Shown(token=HYPOTHESIS, text="c")])
    assert [(str(placed.token), placed.segment, placed.start, placed.end) for placed in built.tokens] == [
        ("character:a", 0, 0, 1),
        ("character:b", 0, 1, 2),
        ("character:c", 1, 0, 1),
        ("segment:premise", 0, 0, 2),
        ("segment:hypothesis", 1, 0, 1),
    ]


@pytest.mark.spec("SEGMENTS-1", "SEGMENTS-2", "SEGMENTS-3")
@given(texts=st.lists(st.text(min_size=1), min_size=1, max_size=4))
def test_every_segment_covers_its_own_text(texts: list[str]) -> None:
    """Reading the characters under a segment gives its text back, whatever is in it."""
    segments = [Shown(token=Token(segment=str(number)), text=text) for number, text in enumerate(texts)]
    built = SegmentInput()(segments)
    characters = [placed for placed in built.tokens if placed.token.key == "character"]
    spans = [placed for placed in built.tokens if placed.token.key == "segment"]
    read = ["".join(c.token.value for c in characters if c.segment == span.segment) for span in spans]
    assert read == texts
    assert [(span.segment, span.start, span.end) for span in spans] == [(n, 0, len(t)) for n, t in enumerate(texts)]
    places = [(number, place, place + 1) for number, text in enumerate(texts) for place in range(len(text))]
    assert [(placed.segment, placed.start, placed.end) for placed in characters] == places
    assert built.length == sum(map(len, texts))


@pytest.mark.spec("SEGMENTS-4")
def test_a_segment_without_text_is_refused() -> None:
    """An empty sentence is a mistake in the data, not something to ask about."""
    with pytest.raises(ValueError, match="'segment:premise' has no text"):
        Shown(token=PREMISE, text="")


@pytest.mark.spec("SEGMENTS-5")
def test_the_control_hides_the_first_text() -> None:
    """Nothing of the first text is left, not even its length."""
    first, last = Shown(token=PREMISE, text="ab"), Shown(token=HYPOTHESIS, text="c")
    assert LastSegmentInput()([first, last]) == SegmentInput()([last])
