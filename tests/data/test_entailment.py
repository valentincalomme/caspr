"""Tests of the entailment request and the ten made-up pairs."""

from collections import Counter

from caspr.data.entailment import CONTRADICTION, ENTAILMENT, NEUTRAL, TASK, entailment_request
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs


def test_the_task_covers_both_sentences() -> None:
    """A task about a pair is placed on the pair. Thesis: 3.4.4."""
    request = entailment_request("a dog runs", "an animal runs", build=SegmentInput())
    assert (request.task.token, request.task.segment, request.task.start, request.task.end) == (TASK, None, 0, 24)
    assert request.candidates == (ENTAILMENT, NEUTRAL, CONTRADICTION)


def test_the_ten_pairs_use_every_answer() -> None:
    """Always giving the same answer can't solve them."""
    answers = Counter(answer for example in ten_pairs(build=SegmentInput()) for answer in example.answers())
    assert answers == {ENTAILMENT: 4, NEUTRAL: 3, CONTRADICTION: 3}
