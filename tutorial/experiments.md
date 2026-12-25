# Experiments

An experiment is a file with settings. To compare two models you change the file and not the code.

## The file

This is `animals.toml`, a tiny one that compares three kinds of features with two seeds each:

<!-- code: tests/usage/animals.toml -->
```toml
name = "animals"
answers = "nothing"     # or the research question, such as "RQ1"
depth = "short"

[data]
language = "en"
segments = "all"
word_pairs.kind = "none"
features.levels = 2     # how far features of features are followed

[model]
size = 16
layers = 1
reader_layers = 1
heads = 2
dropout = 0.0
merge = { kind = "gated" }

[sampler]
kind = "everything"     # every example once per round

[training]
rounds = 2
batch_size = 4
learning_rate = 1e-3
weight_decay = 0.05
margin = 0.2
look_every = 1

[[stop]]
kind = "nothing left to learn"

[vary]
seed = [0, 1]
data.features.kind = ["none", "default", "shuffled"]
```

Everything under `[vary]` gets a list, and every combination becomes one run: 2 seeds × 3 kinds of features = 6 runs.

<!-- code: tests/usage/test_experiments.py:run-imports -->
```python
from caspr.experiments.run import run_all
from caspr.experiments.settings import read_experiment
from caspr.experiments.table import tables
from caspr.experiments.version import Version
from caspr.tracking.tracker import MemoryTracker
```

<!-- code: tests/usage/test_experiments.py:read -->
```python
experiment = read_experiment(folder / "animals.toml")

assert experiment.varied == ("seed", "data.features.kind")
assert len(experiment.runs) == 6
```

A setting that is missing or misspelled is an error that names it. There are no silent defaults.

<!-- code: tests/usage/test_experiments.py:mistake -->
```python
with pytest.raises(ValueError, match=r"missing: runs\[0\]\.training\.margin"):
    read_experiment(path)
```

## Run it

The file for SICK is in `experiments/`. This downloads the data, does all runs and prints a table:

```console
uv run python -m caspr.experiments.run experiments/sick.toml
```

You can break it off and start it again. Finished runs are skipped, and an unfinished one goes on from its last round. The runs are recorded in `runs/runs.db`.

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

The command always reads SICK. From Python you can pass another function that reads the data, such as the one from [your own data](data.md). This one keeps the records in memory:

<!-- code: tests/usage/test_experiments.py:run -->
```python
tracker = MemoryTracker()
run_all(
    experiment,
    version=Version(commit="none", code="tutorial", trial=False),
    tracker=tracker,
    folder=tmp_path,
    read=lambda language: read_sentences(),  # noqa: ARG005, there is one language only
)
table = tables(experiment, tracker.finished(experiment.name))

assert table.startswith("animals, short depth, 6 of 6 runs")
```

The table has one line for every combination, with the average score, the score of every seed, and two references that need no neural network. With pairs this few, the scores mean nothing.
