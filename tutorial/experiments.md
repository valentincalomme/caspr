# Experiments

An experiment is a file with settings. To compare two models you change the file and not the code.

## The file

A run has four parts, and each has a file of its own:

| Part | Folder | What it says |
|---|---|---|
| **Features** | `features/` | What is known about tokens, and the size of their vectors |
| **Model** | `model/` | The encoder and the reader, and their size |
| **Tasks** | `tasks/` | What to learn, from which data, and how the tasks are mixed |
| **Training** | `training/` | How long, when to stop, and what to keep along the way |

An experiment names one file for each. This is `animals.toml`, a tiny one that compares three kinds of features with two seeds each:

<!-- code: tests/usage/animals.toml -->
```toml
name = "animals"
description = "Do features help on a handful of pairs about animals?"
model = "tiny"          # model/tiny.toml
tasks = "animals"       # tasks/animals.toml
training = "short"      # training/short.toml

[override]
training.batch_size = 2

[sweep]
features = ["none", "default", "shuffled"]
seed = [0, 1]
```

- **`name`** identifies the experiment, and **`description`** says what it is for.
- **`[override]`** changes a single setting of those files.
- **`[sweep]`** gives one run for every combination: 3 kinds of features × 2 seeds = 6 runs. It can hold names of files, as here, or single settings, such as `model.projection`. Some parts have more than one version: `features.merge.kind = ["gated", "ungrouped"]` compares two ways to merge features.

<!-- code: tests/usage/test_experiments.py:run-imports -->
```python
from caspr.data.adapters import Adapter, Corpus, Take, TakeSegment
from caspr.data.sources import ListSource
from caspr.experiments.run import run_all
from caspr.experiments.settings import RunSettings, parse, read_experiment, to_toml
from caspr.experiments.table import tables
from caspr.experiments.version import Version
from caspr.tracking.tracker import MemoryTracker
```

<!-- code: tests/usage/test_experiments.py:read -->
```python
experiment = read_experiment(folder / "animals.toml")

assert experiment.swept == ("features", "seed")
assert experiment.labels[0] == ("none", "0")
assert len(experiment.runs) == 6
assert experiment.runs[0].training.batch_size == 2
```

A setting that is missing or misspelled is an error that names it. There are no silent defaults.

<!-- code: tests/usage/test_experiments.py:mistake -->
```python
with pytest.raises(ValueError, match=r"training\.batchsize: Unexpected keyword argument"):
    read_experiment(path)
```

## The four parts

**Features.** Every file with features has its own table. The ones that CASPr comes with need no path. For your own, add `path = "my_features.toml"`.

<!-- code: tests/usage/features/default.toml -->
```toml
size = 16
levels = 2              # how far features of features are followed
merge.kind = "gated"

[files.characters]      # comes with CASPr, so it needs no path
[files.languages]
```

**Model.** Its size has nothing to do with that of the features. Dense layers connect the two. `segments` says how attention tells several texts in one input apart: they count on (`"running on"`), they have a number (`"numbered"`), or every head learns how much to look at other segments (`"related"`).

<!-- code: tests/usage/model/tiny.toml -->
```toml
size = 32
dropout = 0.0
projection = "tanh"     # in the range of the candidates, or "no limit"
segments = "numbered"   # how attention tells segments apart: also "related" or "running on"

[encoder]
kind = "transformer"
layers = 1
heads = 2

[reader]
kind = "attention"
layers = 1
heads = 2
```

**Tasks.** Every task has a name, which comes back in the scores: `entailment/test`.

<!-- code: tests/usage/tasks/animals.toml -->
```toml
[sampler]
kind = "everything"     # every example once per round

[data.animals]
source = "made up"
language = "en"
split = { train = 50, dev = 25, test = 25, seed = 0 }  # percent. The same for every task on this data

[named.entailment]      # supervised: there is a label
kind = "label"
data = "animals"
concept = "entailment"
metric = "accuracy"
train_records = "all"   # or a number, and the same for dev_records and test_records

[named.shuffled_words]  # self-supervised: the text itself gives the answer
kind = "changed or not"
data = "animals"
change = "shuffled words"
metric = "accuracy"
```

Data and tasks are apart. The split belongs to the data, so both tasks here train on the same texts, and neither sees a text of the test. Texts that belong together stay together, so the parts can be slightly off. With `stratified_by = "entailment"` in the split, every label of that kind keeps its share.

With `train_records = 3`, a task learns from only three of the training records. Every seed gets other ones, so that the result doesn't depend on which three. The other tasks and the test stay the same.

These are the kinds of tasks on data:

| `kind` | What is asked |
|---|---|
| `"label"` | Which value a label has: of the whole input, or with `asked_of` of every segment or word |
| `"rank"` | Which segment comes before which, between a `low` and a `high` end |
| `"text"` | A text to write, such as a translation |
| `"changed or not"` | Whether the text was changed in some way |
| `"hidden character"`, `"hidden word"` | What was hidden |
| `"missing space"` | Where the spaces were |
| `"order"` | In which order the segments were |

With `known = ["language"]`, a task tells the model the language as a feature.

**Training.** The first rule under `stop` that applies ends the run.

<!-- code: tests/usage/training/short.toml -->
```toml
rounds = 2
batch_size = 4
learning_rate = 1e-3
weight_decay = 0.05
epsilon = 0.001         # two distances that differ by less are not told apart

[stop.learned]
kind = "nothing left to learn"

[metrics]
every = 1               # round

[checkpoints]
every = 1

[logging]
kind = "mlflow"
file = "runs/runs.db"
```

All settings of a run can also be written as one text, and read back. Such a file is kept next to every trained model.

<!-- code: tests/usage/test_experiments.py:write -->
```python
text = to_toml(experiment.runs[0])

assert "[model.encoder]" in text
assert parse(RunSettings, tomllib.loads(text)) == experiment.runs[0]
```

## Run it

The file for SICK is in `experiments/`. This downloads the data, does all runs and prints a table:

```console
uv run python -m caspr.experiments.run experiments/sick.toml
```

You can break it off and start it again. Finished runs are skipped, and an unfinished one goes on from its last round. The runs are recorded in `runs/runs.db`. Every run gets an ID that starts with the time, so runs sort from old to new. Its model is kept in `runs/models` under that ID.

To see only the table, or to look at the runs in a browser:

```console
uv run python -m caspr.experiments.table experiments/sick.toml
uv run mlflow ui --backend-store-uri sqlite:///runs/runs.db
```

To check that a dataset and its tasks work before a long run, let a small model learn 32 samples by heart. Without `--only`, it does that for every task, dataset and language that is in `experiments/tasks/`:

```console
uv run python -m caspr.experiments.by_heart experiments/by_heart.toml --only massive/nl
```

To find out how fast your machine is before a long run:

```console
uv run python -m caspr.experiments.speed
```

> **Trials**
>
> A run with changes that are not committed is a trial. It is recorded, but never gets into a table.

## Run it on your own data

The command knows one source of data so far. From Python you can pass another function that reads the data. This one uses a `Corpus`, as in [your own data](data.md):

<!-- code: tests/usage/test_experiments.py:pairs -->
```python
SENTENCES = (
    ("a dog runs", "an animal runs", "entailment"),
    ("a dog runs", "no dog runs", "contradiction"),
    ("a cat sleeps", "an animal sleeps", "entailment"),
    ("a cat sleeps", "a cat dreams", "neutral"),
    ("a bird sings", "no bird sings", "contradiction"),
    ("a bird sings", "a bird flies", "neutral"),
    ("a horse eats", "an animal eats", "entailment"),
    ("a horse eats", "a horse drinks", "neutral"),
)

animals = Corpus(
    name="animals",
    open=lambda: ListSource([dict(zip(("one", "other", "relation"), row, strict=True)) for row in SENTENCES]),
    adapter=Adapter(
        segments=(TakeSegment(key="one", into="premise"), TakeSegment(key="other", into="hypothesis")),
        labels=(Take(key="relation", into="entailment"),),
    ),
)
```

The records of the runs are kept in memory here:

<!-- code: tests/usage/test_experiments.py:run -->
```python
tracker = MemoryTracker()
run_all(
    experiment,
    version=Version(commit="none", code="tutorial", trial=False),
    tracker=tracker,
    folder=tmp_path,
    read=lambda data, needs: animals.read(data.split, needs=needs),
)
table = tables(experiment, tracker.finished(experiment.name))

assert table.startswith("animals, 6 of 6 runs")
```

The table has one line for every combination, with the average score, the score of every seed, and two references that need no neural network. With pairs this few, the scores mean nothing.

Next: [add something new to a trained model](adapting.md).
