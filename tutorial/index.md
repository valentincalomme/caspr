# Start here

CASPr is a small language model that is told what is already known. A normal model has to find out from data that "a" and "é" are both vowels. Here you declare it, and the model can use it from the first example on.

The library builds everything from one kind of thing: a **token**, with a key, a value and features. A letter is a token, and so are a label and a task.

## Install

The code needs Python 3.15 and uv 0.14 or newer. From the top folder of the repository:

```console
uv sync
```

## The shortest example

Does "a dog runs" entail "an animal runs"? This trains a small model on ten made-up pairs of sentences, and then asks it about the first one. It takes a few seconds without a graphics card.

<!-- code: tests/usage/test_quick_start.py:imports -->
```python
from caspr.data.entailment import ENTAILMENT
from caspr.data.features import Declare
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.first_prediction import learn_by_heart
```

<!-- code: tests/usage/test_quick_start.py:learn -->
```python
declare = Declare(levels=1)
examples = [declare.example(example) for example in ten_pairs(build=SegmentInput())]
predictor, _ = learn_by_heart(examples, seed=0, rounds=300)

a_dog_runs = examples[0]
assert predictor.predict(a_dog_runs.requests()[0]).answer == ENTAILMENT
```

The model has learned these ten pairs by heart. That shows that the parts work together, and says nothing about language.

There is a command that does the same without features, and prints the answer to every pair:

```console
uv run python -m caspr.experiments.first_prediction
```

## What happens in between

| Step | What it does | Page |
|---|---|---|
| 1 | Makes tokens from letters, labels and tasks | [Tokens](tokens.md) |
| 2 | Says what is known about them | [Features](features.md) |
| 3 | Places a task on a text, with the answers to choose from | [Requests](requests.md) |
| 4 | Turns every token and its features into one vector | [Vectors](vectors.md) |
| 5 | Lets the task read the text, and picks the nearest answer | [The model](model.md) |
| 6 | Learns from examples | [Training](training.md) |

After that come [saving a model](saving.md), [your own data](data.md), [letting the model write](producing.md), [templates](templates.md), [several tasks at once](several-tasks.md), [experiments](experiments.md) that can be repeated, and [adding something new](adapting.md) to a trained model.

Every example in these pages is part of a test in `tests/usage`, so it runs. An `assert` shows what a line gives, and `pytest.raises` shows the error you get after a mistake.
