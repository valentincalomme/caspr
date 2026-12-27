# Let it write

<!-- code: tests/usage/test_producing.py:imports -->
```python
from collections.abc import Sequence

from caspr.core.requests import Request
from caspr.core.tokens import Token
from caspr.data.records import Label, Origin, Record, Segment, Text
from caspr.data.tasks import END, Annotator, Task, make_examples, write
from caspr.experiments.first_prediction import learn_by_heart
```

A task can also ask for a text. The model then gives one character at a time, and every character is a choice from candidates, as in any other task.

<!-- code: tests/usage/test_producing.py:task -->
```python
pairs = [("dog", "dogs"), ("baby", "babies"), ("bus", "buses")]
records = [
    Record(
        origin=Origin(source="made up", position=position),
        segments=(Segment(name="word", text=singular),),
        labels=(Label("plural", Text(plural)),),
    )
    for position, (singular, plural) in enumerate(pairs)
]
spaces = {"character": tuple("abcdefghijklmnopqrstuvwxyz")}

plural = Task(concept="plural", answer=Text)
annotator = Annotator(tasks=(plural,))
```

A label with a `Text` is something to write. Each record becomes one example per character. What is written so far is a segment of its own, and the task stands right behind it, where the next character will come. The last answer says that the text ends.

<!-- code: tests/usage/test_producing.py:examples -->
```python
examples = make_examples(annotator, records, spaces=spaces, seed="0")

answers = [answer for example in examples for answer in example.answers()]
assert [answer.value for answer in answers[:5]] == ["d", "o", "g", "s", "end"]
assert answers[4] == END
```

In training, the model sees the right characters so far. When it writes, it sees its own.

<!-- code: tests/usage/test_producing.py:write -->
```python
predictor, _ = learn_by_heart(examples, seed=0, rounds=300)

def predict(requests: Sequence[Request]) -> list[Token]:
    return [prediction.answer for prediction in predictor.predict_all(requests)]

written = write(annotator, records, task=plural, spaces=spaces, predict=predict, at_most=10)
assert written == ["dogs", "babies", "buses"]
```

The model has learned three words by heart, which says nothing about new ones. It reads the whole text again for every character, so long texts are slow.

Next: [train on several tasks at once](several-tasks.md).
