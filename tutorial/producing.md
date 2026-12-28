# Let it write

<!-- code: tests/usage/test_producing.py:imports -->
```python
from caspr.data.records import Label, Origin, Record, Segment, Text
from caspr.data.tasks import Annotator, RenewedExamples, Task, make_examples
from caspr.experiments.first_prediction import learn_by_heart
from caspr.model.producer import AllAtOnce, InRounds, OneAtATime, write
```

A task can also ask for a text. Every character of it is a choice from candidates, as in any other task.

<!-- code: tests/usage/test_producing.py:task -->
```python
PAIRS = [("dog", "dogs"), ("baby", "babies"), ("bus", "buses")]
RECORDS = [
    Record(
        origin=Origin(source="made up", position=position),
        segments=(Segment(name="word", text=singular),),
        labels=(Label("plural", Text(plural)),),
    )
    for position, (singular, plural) in enumerate(PAIRS)
]
SPACES = {"character": tuple("abcdefghijklmnopqrstuvwxyz")}
PLURAL = Task(concept="plural", answer=Text)
```

A label with a `Text` is something to write. The text is asked for in one example, with a target for every character. The task is placed right behind the text that is read, where the character will come. The last answer says that the new text ends.

<!-- code: tests/usage/test_producing.py:examples -->
```python
producer = OneAtATime()
annotator = Annotator(tasks=(PLURAL,), producer=producer)
examples = make_examples(annotator, RECORDS, spaces=SPACES, seed="0")

dogs = examples[0]
assert [answer.value for answer in dogs.answers()] == ["d", "o", "g", "s", "end"]
assert [placed.token.value for placed in dogs.targets[3].written] == ["d", "o", "g"]
```

What is written already is not a part of the input. Only the target that needs it sees it. Here the "s" sees the three characters before it.

In training, the model sees the right characters. When it writes, it sees its own:

<!-- code: tests/usage/test_producing.py:write -->
```python
predictor, _ = learn_by_heart(examples, seed=0, rounds=300)

texts = [annotator.new_text(PLURAL, record, spaces=SPACES) for record in RECORDS]
assert write(predictor, producer, texts, at_most=10) == ["dogs", "babies", "buses"]
```

The model reads every input once, however long the text that it writes. It has learned three words by heart, which says nothing about new ones.

## Three ways

A producer decides which characters are asked for together, and what each of them sees:

| Producer | A character sees | Good to know |
|---|---|---|
| `OneAtATime()` | All before it | Asks the model once for every character |
| `AllAtOnce()` | None | Asks once in total. Goes wrong if several texts are right, because the characters don't know which one the others chose |
| `InRounds(rounds=10)` | All that are not asked for in this round | Starts all at once. Then it asks for the least certain characters again, fewer in every round |

A model has to be trained in the way that it will write. Only the producer changes:

<!-- code: tests/usage/test_producing.py:others -->
```python
annotator = Annotator(tasks=(PLURAL,), producer=producer)
renewed = RenewedExamples(annotator, RECORDS, spaces=SPACES, seed="0")
examples = [renewed.in_round(0)(position) for position in range(len(renewed))]
predictor, _ = learn_by_heart(examples, seed=0, rounds=300, in_round=renewed.in_round)

texts = [annotator.new_text(PLURAL, record, spaces=SPACES) for record in RECORDS]
assert write(predictor, producer, texts, at_most=10) == ["dogs", "babies", "buses"]
```

`InRounds` hides other characters in every round of training. That is what `RenewedExamples` and `in_round` are for. The other two always ask the same.

In a settings file, a task that writes a text names its way with `producer.kind = "one at a time"`. See [experiments](experiments.md).

Next: [train on several tasks at once](several-tasks.md).
