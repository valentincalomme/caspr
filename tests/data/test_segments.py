"""Tests of building an input from segments."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.core.tokens import Token
from caspr.data.segments import LastSegmentInput, Segment, SegmentInput

PREMISE, HYPOTHESIS = Token.of("segment:premise"), Token.of("segment:hypothesis")


@pytest.mark.spec("SEGMENTS-1", "SEGMENTS-2", "SEGMENTS-3")
def test_a_small_input_is_exactly_this() -> None:
    """The whole result written out, for two very short texts."""
    built = SegmentInput()([Segment(token=PREMISE, text="ab"), Segment(token=HYPOTHESIS, text="c")])
    assert [(str(placed.token), placed.start, placed.end) for placed in built.tokens] == [
        ("character:a", 0, 1),
        ("character:b", 1, 2),
        ("character:c", 2, 3),
        ("segment:premise", 0, 2),
        ("segment:hypothesis", 2, 3),
    ]


@pytest.mark.spec("SEGMENTS-1", "SEGMENTS-2", "SEGMENTS-3")
@given(texts=st.lists(st.text(min_size=1), min_size=1, max_size=4))
def test_every_segment_covers_its_own_text(texts: list[str]) -> None:
    """Reading the characters under a segment gives its text back, whatever is in it."""
    segments = [Segment(token=Token.of(f"segment:{number}"), text=text) for number, text in enumerate(texts)]
    built = SegmentInput()(segments)
    characters = [placed for placed in built.tokens if placed.token.key == "character"]
    spans = [placed for placed in built.tokens if placed.token.key == "segment"]
    assert [(placed.start, placed.end) for placed in characters] == [(i, i + 1) for i in range(built.length)]
    assert ["".join(c.token.value for c in characters[span.start : span.end]) for span in spans] == texts


@pytest.mark.spec("SEGMENTS-4")
def test_a_segment_without_text_is_refused() -> None:
    """An empty sentence is a mistake in the data, not something to ask about."""
    with pytest.raises(ValueError, match="'segment:premise' has no text"):
        Segment(token=PREMISE, text="")


@pytest.mark.spec("SEGMENTS-5")
def test_the_control_hides_the_first_text() -> None:
    """Nothing of the first text is left, not even its length."""
    first, last = Segment(token=PREMISE, text="ab"), Segment(token=HYPOTHESIS, text="c")
    assert LastSegmentInput()([first, last]) == SegmentInput()([last])
