# Your own data

<!-- code: tests/usage/test_experiments.py:data-imports -->
```python
import pytest

from caspr.core.tokens import Token
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, HYPOTHESIS, NEUTRAL, PREMISE
from caspr.data.items import Dataset, Item, Label, Origin, divide
from caspr.data.segments import Segment, SegmentInput
from caspr.data.self_supervised import ChangedOrNot, shuffle_words
from caspr.data.splits import SplitPlan
from caspr.data.tasks import AskLabel, RenewedExamples, make_examples
```

These sentences are made up, and stand for whatever you have.

<!-- code: tests/usage/test_experiments.py:pairs -->
```python
SENTENCES = (
    ("a dog runs", "an animal runs", ENTAILMENT),
    ("a dog runs", "no dog runs", CONTRADICTION),
    ("a cat sleeps", "an animal sleeps", ENTAILMENT),
    ("a cat sleeps", "a cat dreams", NEUTRAL),
    ("a bird sings", "no bird sings", CONTRADICTION),
    ("a bird sings", "a bird flies", NEUTRAL),
    ("a horse eats", "an animal eats", ENTAILMENT),
    ("a horse eats", "a horse drinks", NEUTRAL),
)
```

An `Item` holds one or more segments of text, and labels. Its `Origin` says where it comes from, so that every example can be traced back.

<!-- code: tests/usage/test_experiments.py:dataset -->
```python
def read_sentences(plan: SplitPlan) -> Dataset:
    """Turn the sentences into items, and give each a split."""
    items = [
        Item(
            origin=Origin(source="made up", item=str(line), line=line, language="en"),
            segments=(Segment(token=PREMISE, text=premise), Segment(token=HYPOTHESIS, text=hypothesis)),
            labels=(Label(field="entailment", value=answer),),
        )
        for line, (premise, hypothesis, answer) in enumerate(SENTENCES)
    ]
    return divide(items, plan)
```

`divide` gives every item a split, by percentage. Items that share a text stay together, so no text is in two splits. This happens before any task sees the items, so it holds for all tasks.

<!-- code: tests/usage/test_experiments.py:splits -->
```python
dataset = read_sentences(SplitPlan(train=50, dev=25, test=25, seed=0))
assert {split: len(items) for split, items in dataset.splits.items()} == {"train": 4, "dev": 2, "test": 2}

train, _, test = ({text for item in items for text in item.texts()} for items in dataset.splits.values())
assert train.isdisjoint(test)
```

If all items are connected through shared sentences, they all go to training. That happens with the ten pairs of the earlier pages.

## Items without labels

An item doesn't need a label, and a label can be about a part of the text:

<!-- code: tests/usage/test_experiments.py:other-items -->
```python
origin = Origin(source="made up", item="1", line=1, language="en")
segments = (Segment(token=Token(segment="text"), text="wake me at nine"),)

plain = Item(origin=origin, segments=segments)
labeled = Item(
    origin=origin,
    segments=segments,
    labels=(
        Label(field="intent", value=Token(intent="set_alarm")),
        Label(field="slot", value=Token(slot="time"), start=11, end=15),
    ),
)
```

## From items to examples

A **task** turns items into examples. Examples have the same type for every task, so one model can learn from all of them together.

- **Supervised:** `AskLabel` asks for the label of one field.
- **Self-supervised:** `ChangedOrNot` changes about half of the texts, and asks whether this one was. No labels are needed. The other self-supervised tasks hide characters, remove spaces, or swap the second half of a text.

<!-- code: tests/usage/test_experiments.py:to-examples -->
```python
entailment = AskLabel(
    task=Token(task="entailment"),
    field="entailment",
    candidates=dataset.values("entailment"),
    build=SegmentInput(),
)
shuffled = ChangedOrNot(task=Token(task="shuffled_words"), change=shuffle_words)

items = dataset.splits["train"]
examples = [*make_examples(entailment, items, seed="0"), *make_examples(shuffled, items, seed="0")]

assert {str(example.request.task.token) for example in examples} == {"task:entailment", "task:shuffled_words"}
assert {str(example.answer) for example in examples[4:]} == {"answer:yes", "answer:no"}
```

One text gives many self-supervised examples. `RenewedExamples` makes other ones in every round, about the same texts. The seed and the number of the round decide which, so they can be made again:

<!-- code: tests/usage/test_experiments.py:renewed -->
```python
renewed = RenewedExamples(shuffled, items, seed="0")
first, second, again = renewed.in_round(1), renewed.in_round(2), renewed.in_round(1)

positions = range(len(renewed))
assert [first(position) for position in positions] != [second(position) for position in positions]
assert [first(position) for position in positions] == [again(position) for position in positions]
```

From here on it is the same as in [training](training.md): declare features, make a vocabulary, train.

`dataset.report()` counts the items per split and label, and what was dropped with the reason.

Next: [let the model write](producing.md).
