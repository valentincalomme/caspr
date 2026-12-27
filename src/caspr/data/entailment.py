"""Entailment: does the first sentence entail the second? The same request for every dataset that asks this."""

from caspr.core.requests import PlacedToken, Request
from caspr.core.tokens import Token
from caspr.data.segments import InputBuilder, Shown

TASK = Token(task="entailment")
PREMISE = Token(segment="premise")
HYPOTHESIS = Token(segment="hypothesis")
ENTAILMENT = Token(relation="entailment")
NEUTRAL = Token(relation="neutral")
CONTRADICTION = Token(relation="contradiction")


def entailment_request(premise: str, hypothesis: str, *, build: InputBuilder) -> Request:
    """Place the task on both sentences together."""
    text = build([Shown(token=PREMISE, text=premise), Shown(token=HYPOTHESIS, text=hypothesis)])
    task = PlacedToken(token=TASK, segment=None, start=0, end=text.length)
    return Request(input=text, task=task, candidates=(ENTAILMENT, NEUTRAL, CONTRADICTION))
