"""Entailment: does the first sentence entail the second? The same request for every dataset that asks this."""

from caspr.core.requests import PlacedToken, Request
from caspr.core.tokens import Token
from caspr.data.segments import InputBuilder, Segment

TASK = Token.of("task:entailment")
PREMISE = Token.of("segment:premise")
HYPOTHESIS = Token.of("segment:hypothesis")
ENTAILMENT = Token.of("relation:entailment")
NEUTRAL = Token.of("relation:neutral")
CONTRADICTION = Token.of("relation:contradiction")


def entailment_request(premise: str, hypothesis: str, *, build: InputBuilder) -> Request:
    """Place the task on both sentences together."""
    text = build([Segment(token=PREMISE, text=premise), Segment(token=HYPOTHESIS, text=hypothesis)])
    task = PlacedToken(token=TASK, start=0, end=text.length)
    return Request(input=text, task=task, candidates=(ENTAILMENT, NEUTRAL, CONTRADICTION))
