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
- **`[sweep]`** gives one run for every combination: 3 kinds of features × 2 seeds = 6 runs. It can hold names of files, as here, or single settings, such as `model.projection`.

<!-- code: tests/usage/test_experiments.py:run-imports -->
```python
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

**Model.** Its size has nothing to do with that of the features. Dense layers connect the two.

<!-- code: tests/usage/model/tiny.toml -->
```toml
size = 32
dropout = 0.0
projection = "tanh"     # in the range of the candidates, or "no limit"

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
field = "entailment"
metric = "accuracy"
train_items = "all"     # or a number, and the same for dev_items and test_items

[named.shuffled_words]  # self-supervised: the text itself gives the answer
kind = "changed or not"
data = "animals"
change = "shuffled words"
metric = "accuracy"
```

Data and tasks are apart. The split belongs to the data, so both tasks here train on the same texts, and neither sees a text of the test. Texts that belong together stay together, so the parts can be slightly off. With `stratified_by = "entailment"` in the split, every label of that field keeps its share.

With `train_items = 3`, a task learns from only three of the training items. The other tasks and the test stay the same.

**Training.** The first rule under `stop` that applies ends the run.

<!-- code: tests/usage/training/short.toml -->
```toml
rounds = 2
batch_size = 4
learning_rate = 1e-3
weight_decay = 0.05
margin = 0.0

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

To find out how fast your machine is before a long run:

```console
uv run python -m caspr.experiments.speed
```

> **Trials**
>
> A run with changes that are not committed is a trial. It is recorded, but never gets into a table.

## Run it on your own data

The command knows one source of data so far. From Python you can pass another function that reads the data, such as the one from [your own data](data.md). This one keeps the records in memory:

<!-- code: tests/usage/test_experiments.py:run -->
```python
tracker = MemoryTracker()
run_all(
    experiment,
    version=Version(commit="none", code="tutorial", trial=False),
    tracker=tracker,
    folder=tmp_path,
    read=lambda data: read_sentences(data.split),
)
table = tables(experiment, tracker.finished(experiment.name))

assert table.startswith("animals, 6 of 6 runs")
```

The table has one line for every combination, with the average score, the score of every seed, and two references that need no neural network. With pairs this few, the scores mean nothing.
