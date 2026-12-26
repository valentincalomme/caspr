# Your own data

<!-- code: tests/usage/test_experiments.py:data-imports -->
```python
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, NEUTRAL
from caspr.data.pairs import Dataset, Origin, Pair, pair_examples
from caspr.data.segments import SegmentInput
from caspr.data.splits import SplitPlan, split_by_text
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

A `Pair` holds two sentences and the answer. Its `Origin` says where it comes from, so that every example can be traced back.

<!-- code: tests/usage/test_experiments.py:dataset -->
```python
def read_sentences() -> Dataset:
    """Turn the sentences into pairs, each with an origin and a split."""
    texts = [{premise, hypothesis} for premise, hypothesis, _ in SENTENCES]
    labels = [answer.value for _, _, answer in SENTENCES]
    plan = SplitPlan(kind="random", items="all", train=50, dev=25, test=25, seed=0)
    splits = split_by_text(texts, labels, plan)
    pairs = [
        Pair(
            origin=Origin(source="made up", item=str(line), line=line, language="en"),
            split=split,
            premise=premise,
            hypothesis=hypothesis,
            answer=answer,
        )
        for line, ((premise, hypothesis, answer), split) in enumerate(zip(SENTENCES, splits, strict=True))
        if split is not None  # not taken, if the plan asks for fewer items
    ]
    return Dataset(pairs=tuple(pairs), dropped=())
```

`split_by_text` divides the pairs over training, development and test, by the percentages of the plan. Pairs that share a sentence stay together, so no sentence is in two splits.

<!-- code: tests/usage/test_experiments.py:splits -->
```python
dataset = read_sentences()
assert [len(dataset.split(name)) for name in ("train", "dev", "test")] == [4, 2, 2]

texts = {name: {pair.premise for pair in dataset.split(name)} for name in ("train", "dev", "test")}
assert texts["train"].isdisjoint(texts["test"] | texts["dev"])
```

If all pairs are connected through shared sentences, they all go to training. That happens with the ten pairs of the earlier pages.

## From pairs to examples

<!-- code: tests/usage/test_experiments.py:to-examples -->
```python
examples = pair_examples(dataset.split("train"), build=SegmentInput())

assert len(examples) == 4
```

From here on it is the same as in [training](training.md): declare features, make a vocabulary, train.

`dataset.report()` counts the pairs per language, split and answer, and what was dropped with the reason.

Next: [train on several tasks at once](several-tasks.md).
