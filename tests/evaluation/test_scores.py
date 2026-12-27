"""Tests of accuracy and of the references, on made-up pairs. The numbers of SICK are checked on the real file."""

import os
from pathlib import Path

import pytest

from caspr.core.requests import Example, Input, PlacedToken, Rank, Ranked, Target
from caspr.core.tokens import Token
from caspr.data.records import Choice, Language, Record
from caspr.data.sick import sick
from caspr.data.splits import SplitPlan
from caspr.evaluation.scores import NEGATIONS, MostCommonAnswer, WordOverlap, accuracy, pairs_in_order, right_answers

YES, NO, MAYBE = Token(relation="entailment"), Token(relation="contradiction"), Token(relation="neutral")
PAIRS = (
    [(f"a {x} runs", f"a {x} runs") for x in "abc"]
    + [(f"a {x} runs", f"no {x} runs") for x in "abc"]
    + [(f"a {x} runs", "one bird sleeps") for x in "abc"]
)
ANSWERS = [YES] * 3 + [NO] * 3 + [MAYBE] * 3


INPUT = Input(tokens=(PlacedToken(token=Token(character="a"), start=0, end=1),))
TASK = PlacedToken(token=Token(task="topic"), segment=None, start=0, end=1)


def overlap() -> WordOverlap:
    """A reference that learned the made-up pairs."""
    return WordOverlap.learn(PAIRS, ANSWERS, negations=frozenset({"no"}))


@pytest.mark.spec("SCORES-1")
def test_accuracy_is_a_percentage() -> None:
    """Three of four right is 75, and nothing to score is an error."""
    assert accuracy([YES, YES, NO, NO], [YES, YES, NO, MAYBE]) == 75
    with pytest.raises(ValueError, match="no answers"):
        accuracy([], [])


@pytest.mark.spec("SCORES-2")
def test_the_most_common_answer_comes_from_training() -> None:
    """The texts play no part."""
    assert MostCommonAnswer.learn([NO, YES, NO]).answer(PAIRS[:2]) == [NO, NO]


@pytest.mark.spec("SCORES-3")
def test_word_overlap_answers_new_words() -> None:
    """It never saw these words, only the same counts."""
    new = [("the fox jumps", "the fox jumps"), ("the fox jumps", "no fox jumps"), ("the fox jumps", "it was a car")]
    assert overlap().answer(new) == [YES, NO, MAYBE]


@pytest.mark.spec("SCORES-3")
def test_word_overlap_can_not_see_the_order() -> None:
    """So it can't tell who bites whom, which is why it is only a reference."""
    assert overlap().answer([("dog bites man", "man bites dog")]) == [YES]


@pytest.mark.spec("SCORES-5")
def test_word_overlap_is_the_same_every_time() -> None:
    """Two references from the same pairs have exactly the same weights."""
    assert overlap().weights.equal(overlap().weights)


@pytest.mark.spec("SCORES-6")
def test_the_nearest_candidate_is_the_answer() -> None:
    """Counted per target, also if an example has several."""
    targets = [Target(task=TASK, candidates=(YES, NO), right=Ranked(answer=answer)) for answer in (YES, NO, NO)]
    examples = [Example(input=INPUT, targets=tuple(targets[:2])), Example(input=INPUT, targets=(targets[2],))]
    near_yes, near_no = {YES: 0.1, NO: 0.2}, {YES: 0.2, NO: 0.1}
    assert right_answers(examples, [[near_yes, near_no], [near_no]]) == 100
    assert right_answers(examples, [[near_yes, near_yes], [near_yes]]) == pytest.approx(100 / 3)


@pytest.mark.spec("SCORES-7")
def test_pairs_in_order_count_every_comparison() -> None:
    """Two ranks make two. Here the better one is nearer to the high end, but not farther from the low end."""
    low, high = Token(quality="bad"), Token(quality="good")
    better, worse = (Target(task=TASK, candidates=(low, high), right=Rank(rank)) for rank in (2, 1))
    example = Example(input=INPUT, targets=(better, worse))
    assert pairs_in_order([example], [[{low: 0.5, high: 0.1}, {low: 0.5, high: 0.4}]]) == 50
    assert pairs_in_order([example], [[{low: 0.5, high: 0.1}, {low: 0.2, high: 0.4}]]) == 100
    with pytest.raises(ValueError, match="no comparisons"):
        pairs_in_order([], [])


def choices(record: Record) -> list[Choice]:
    """What SICK says about a pair."""
    return [label.answer for label in record.about("entailment") if isinstance(label.answer, Choice)]


@pytest.mark.spec("SCORES-4")
@pytest.mark.skipif("CASPR_SICK" not in os.environ, reason="needs the real file, with its path in CASPR_SICK")
@pytest.mark.parametrize(("known", "expected"), [("en", 74.8), ("nl", 73.1)])
def test_the_references_on_sick_are_those_of_the_thesis(known: Language, expected: float) -> None:
    """If one of these changes, the bar in the thesis is wrong."""
    plan = SplitPlan(train=60, dev=20, test=20, seed=0)
    data = sick(lambda: Path(os.environ["CASPR_SICK"]), language=known).read(plan)
    (seen, right), (texts, answers) = (
        (
            [(one.segments[0].text, one.segments[1].text) for one in records],
            [Token(relation=choice.value) for one in records for choice in choices(one)],
        )
        for records in (data.splits["train"], data.splits["test"])
    )
    learned, common = WordOverlap.learn(seen, right, negations=NEGATIONS[known]), MostCommonAnswer.learn(right)
    assert round(accuracy(learned.answer(texts), answers), 1) == expected
    assert round(accuracy(common.answer(texts), answers), 1) == 54.8
