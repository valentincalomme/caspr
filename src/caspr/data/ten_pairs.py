"""Ten made-up sentence pairs, to check that the code can learn. Not a dataset, and they say nothing about language."""

from caspr.core.requests import Example
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, NEUTRAL, entailment_request
from caspr.data.segments import InputBuilder

PAIRS = (
    ("a dog runs", "an animal runs", ENTAILMENT),
    ("an animal runs", "a dog runs", NEUTRAL),
    ("a dog runs", "no dog runs", CONTRADICTION),
    ("a dog runs", "a dog moves", ENTAILMENT),
    ("a dog moves", "a dog runs", NEUTRAL),
    ("a cat sleeps", "an animal sleeps", ENTAILMENT),
    ("a cat sleeps", "no cat sleeps", CONTRADICTION),
    ("a cat sleeps", "a dog runs", NEUTRAL),
    ("no animal runs", "a dog runs", CONTRADICTION),
    ("no animal runs", "no dog runs", ENTAILMENT),
)


def ten_pairs(*, build: InputBuilder) -> tuple[Example, ...]:
    """Turn the ten pairs into examples."""
    return tuple(
        Example.single(request=entailment_request(premise, hypothesis, build=build), answer=answer)
        for premise, hypothesis, answer in PAIRS
    )
