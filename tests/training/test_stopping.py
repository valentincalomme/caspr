"""Tests of the rules that end training."""

import pytest

from caspr.training.stopping import (
    MaxCompute,
    MaxExamples,
    MaxHours,
    NothingLeftToLearn,
    Progress,
    StopReason,
    StopRule,
    first_reason,
)

CASES: list[tuple[StopRule, Progress, Progress, StopReason]] = [
    (NothingLeftToLearn(), Progress(steps=99), Progress(loss_left=False), "nothing left to learn"),
    (MaxExamples(limit=10), Progress(examples=9), Progress(examples=10), "examples"),
    (MaxCompute(characters=10), Progress(characters=9), Progress(characters=10), "compute"),
    (MaxHours(hours=2), Progress(hours=1.9), Progress(hours=2), "hours"),
]


@pytest.mark.spec("STOPPING-1", "STOPPING-2", "STOPPING-3")
@pytest.mark.parametrize(("rule", "before", "after", "reason"), CASES)
def test_a_rule_stops_at_its_limit(rule: StopRule, before: Progress, after: Progress, reason: StopReason) -> None:
    """Just before the limit training goes on, and at the limit it ends with the reason of this rule."""
    assert rule.check(before) is None
    assert rule.check(after) == reason


@pytest.mark.spec("STOPPING-3")
def test_the_first_rule_that_applies_gives_the_reason() -> None:
    """Rules that don't apply are passed over."""
    rules: list[StopRule] = [MaxHours(hours=1), MaxExamples(limit=5), MaxCompute(characters=5)]
    assert first_reason(rules, Progress(examples=5, characters=5)) == "examples"
    assert first_reason(rules, Progress()) is None
