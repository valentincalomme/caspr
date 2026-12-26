# Let it write

<!-- code: tests/usage/test_producing.py:imports -->
```python
from collections.abc import Sequence
from random import Random

from caspr.core.requests import Request
from caspr.core.tokens import Token
from caspr.data.items import Item, Origin
from caspr.data.segments import Segment, SegmentInput
from caspr.data.tasks import END, Produce
from caspr.experiments.first_prediction import learn_by_heart
```

A task can also ask for a text. The model then gives one character at a time, and every character is a choice from candidates, as in any other task.

<!-- code: tests/usage/test_producing.py:task -->
```python
singular, plural = Token(segment="singular"), Token(segment="plural")
pairs = [("dog", "dogs"), ("baby", "babies"), ("bus", "buses")]
items = [
    Item(
        origin=Origin(source="made up", item=one, line=line, language="en"),
        segments=(Segment(token=singular, text=one), Segment(token=plural, text=several)),
    )
    for line, (one, several) in enumerate(pairs)
]
letters = tuple(Token(character=letter) for letter in "abcdefghijklmnopqrstuvwxyz")
write_plural = Produce(
    task=Token(task="plural"), source=singular, target=plural, characters=letters, build=SegmentInput()
)
```

Each item becomes one example per character. The task stands right behind the text, where the next character will come. The last answer says that the text ends.

<!-- code: tests/usage/test_producing.py:examples -->
```python
examples = write_plural.examples(items, rng=Random(0))  # noqa: S311, not about secrets

assert [example.answer.value for example in examples[:5]] == ["d", "o", "g", "s", "end"]
assert examples[4].answer == END
```

In training, the model sees the right characters so far. When it writes, it sees its own.

<!-- code: tests/usage/test_producing.py:write -->
```python
predictor, _ = learn_by_heart(examples, seed=0, rounds=300)

def answer(requests: Sequence[Request]) -> list[Token]:
    return [prediction.answer for prediction in predictor.predict_all(requests)]

assert write_plural.write(["dog", "baby", "bus"], answer=answer, at_most=10) == ["dogs", "babies", "buses"]
```

The model has learned three words by heart, which says nothing about new ones. It reads the whole text again for every character, so long texts are slow.

Next: [train on several tasks at once](several-tasks.md).
