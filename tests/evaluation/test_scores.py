"""Tests of accuracy and of the references, on made-up pairs. The numbers of SICK are checked on the real file."""

import os
from pathlib import Path

import pytest

from caspr.core.tokens import Token
from caspr.data.pairs import Language
from caspr.data.sick import NEGATIONS, read_sick
from caspr.data.splits import SplitPlan
from caspr.evaluation.scores import MostCommonAnswer, WordOverlap, accuracy

YES, NO, MAYBE = Token(relation="entailment"), Token(relation="contradiction"), Token(relation="neutral")
PAIRS = (
    [(f"a {x} runs", f"a {x} runs") for x in "abc"]
    + [(f"a {x} runs", f"no {x} runs") for x in "abc"]
    + [(f"a {x} runs", "one bird sleeps") for x in "abc"]
)
ANSWERS = [YES] * 3 + [NO] * 3 + [MAYBE] * 3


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


@pytest.mark.spec("SCORES-4")
@pytest.mark.skipif("CASPR_SICK" not in os.environ, reason="needs the real file, with its path in CASPR_SICK")
@pytest.mark.parametrize(("known", "expected"), [("en", 74.8), ("nl", 73.1)])
def test_the_references_on_sick_are_those_of_the_thesis(known: Language, expected: float) -> None:
    """If one of these changes, the bar in the thesis is wrong."""
    plan = SplitPlan(kind="random", items="all", train=60, dev=20, test=20, seed=0)
    data = read_sick(Path(os.environ["CASPR_SICK"]), language=known, split=plan)
    train, test = data.split("train"), data.split("test")
    texts, answers = [(p.premise, p.hypothesis) for p in test], [p.answer for p in test]
    learned = WordOverlap.learn(
        [(p.premise, p.hypothesis) for p in train], [p.answer for p in train], negations=NEGATIONS[known]
    )
    common = MostCommonAnswer.learn([p.answer for p in train])
    assert round(accuracy(learned.answer(texts), answers), 1) == expected
    assert round(accuracy(common.answer(texts), answers), 1) == 54.8
