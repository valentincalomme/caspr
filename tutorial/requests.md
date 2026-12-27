# Requests

A **request** has three parts: an input, a task placed on it, and the candidates to choose from.

<!-- code: tests/usage/test_requests.py:imports -->
```python
from caspr.core.requests import Example, Input, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.data.entailment import ENTAILMENT, entailment_request
from caspr.data.features import Declare
from caspr.data.segments import SegmentInput, Shown
```

## From text to input

Every character becomes a token, and a **segment** is a token that covers a whole text. Each one has a start and an end. The end is exclusive, as in Python.

<!-- code: tests/usage/test_requests.py:segments -->
```python
build = SegmentInput()
text = build([Shown(token=Token(segment="greeting"), text="hi")])

assert [(str(placed.token), placed.start, placed.end) for placed in text.tokens] == [
    ("character:h", 0, 1),
    ("character:i", 1, 2),
    ("segment:greeting", 0, 2),
]
```

You can also place the tokens yourself. This gives the same input:

<!-- code: tests/usage/test_requests.py:by-hand -->
```python
text = Input(
    tokens=(
        PlacedToken(token=Token(character="h"), start=0, end=1),
        PlacedToken(token=Token(character="i"), start=1, end=2),
        PlacedToken(token=Token(segment="greeting"), start=0, end=2),
    )
)

assert text.length == 2
assert text == SegmentInput()([Shown(token=Token(segment="greeting"), text="hi")])
```

With two texts, each has positions of its own, which start at 0. Every token also has the number of its segment. A task on both together has no segment, and counts over all of them.

<!-- code: tests/usage/test_requests.py:two-texts -->
```python
text = SegmentInput()(
    [
        Shown(token=Token(segment="premise"), text="a dog runs"),
        Shown(token=Token(segment="hypothesis"), text="an animal runs"),
    ]
)

premise, hypothesis = text.tokens[-2:]
assert (premise.start, premise.end) == (0, 10)
assert (hypothesis.start, hypothesis.end) == (0, 14)
assert (premise.segment, hypothesis.segment) == (0, 1)
```

## Place a task

A **task** is a token on the text. Its start and end say what it is about, here the whole review.

<!-- code: tests/usage/test_requests.py:request -->
```python
text = SegmentInput()([Shown(token=Token(segment="review"), text="what a lovely film")])
request = Request(
    input=text,
    task=PlacedToken(token=Token(task="sentiment"), start=0, end=text.length),
    candidates=(Token(sentiment="positive"), Token(sentiment="negative")),
)
```

The task doesn't have to cover everything. This one is only about "bad sound", from character 11 to 20:

<!-- code: tests/usage/test_requests.py:part -->
```python
text = SegmentInput()([Shown(token=Token(segment="review"), text="nice film, bad sound")])
about_the_sound = PlacedToken(token=Token(task="sentiment"), start=11, end=20)
request = Request(
    input=text,
    task=about_the_sound,
    candidates=(Token(sentiment="positive"), Token(sentiment="negative")),
)
```

The candidates are ordinary tokens, and every request brings its own. There is no fixed list of labels in the model.

## Add the right answer

An **example** is a request with its answer. That is what a model learns from.

<!-- code: tests/usage/test_requests.py:example -->
```python
example = Example.single(request=request, answer=Token(sentiment="positive"))
```

The answer has to be one of the candidates.

<!-- code: tests/usage/test_requests.py:mistake -->
```python
with pytest.raises(ValueError, match="the answer 'relation:maybe' is not one of the candidates"):
    Example.single(request=request, answer=Token(relation="maybe"))
```

## Entailment

For the running example the library has the request ready:

<!-- code: tests/usage/test_requests.py:entailment -->
```python
request = entailment_request("a dog runs", "an animal runs", build=SegmentInput())
example = Example.single(request=request, answer=ENTAILMENT)

assert [str(token) for token in request.candidates] == [
    "relation:entailment",
    "relation:neutral",
    "relation:contradiction",
]
```

## Declare what is known

So far the tokens in the request have no features. `Declare` looks them up for the input, the task and the candidates, and returns a new request. Without a source it uses what CASPr knows.

<!-- code: tests/usage/test_requests.py:declare -->
```python
request = entailment_request("a dog runs", "an animal runs", build=SegmentInput())
declared = Declare(levels=1).request(request)

first_letter = declared.input.tokens[0].token
assert str(first_letter) == "character:a"
assert "sound:vowel" in [str(feature.token) for feature, _ in first_letter.features]
```

`levels` says how far features of features are followed. It also ends loops: Dutch is similar to German, and German to Dutch, so without a limit this would never stop. For your own features, pass `Declare(source=own, levels=1)`. With `None` as the source, the request stays as it was, so a version without features needs no other code:

<!-- code: tests/usage/test_requests.py:declare-nothing -->
```python
assert Declare(source=None, levels=0).request(request) == request
```

`declare.example(example)` does the same for an example.

## The answer is never given away

If a task asks whether a letter is a vowel, the input must not say so. `Declare` leaves out every feature of the input that has the same key as a candidate.

<!-- code: tests/usage/test_requests.py:hidden -->
```python
text = SegmentInput()([Shown(token=Token(segment="word"), text="é")])
request = Request(
    input=text,
    task=PlacedToken(token=Token(task="sound"), start=0, end=1),
    candidates=(Token(sound="vowel"), Token(sound="consonant")),
)
declared = Declare(levels=1).request(request)

known = [str(feature.token) for feature, _ in declared.input.tokens[0].token.features]
assert "accent:acute" in known
assert "sound:vowel" not in known
```

Next: [turn tokens into vectors](vectors.md).
