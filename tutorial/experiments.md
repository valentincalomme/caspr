# Experiments

An experiment is a file with settings. To compare two models you change the file and not the code.

## The file

This is `animals.toml`, a tiny one that compares three kinds of features with two seeds each:

```toml
--8<-- "tests/usage/animals.toml"
```

Everything under `[vary]` gets a list, and every combination becomes one run: 2 seeds × 3 kinds of features = 6 runs.

```python
--8<-- "tests/usage/test_experiments.py:run-imports"
```

```python
--8<-- "tests/usage/test_experiments.py:read"
```

A setting that is missing or misspelled is an error that names it. There are no silent defaults.

```python
--8<-- "tests/usage/test_experiments.py:mistake"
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

!!! note "Trials"

    A run with changes that are not committed is a trial. It is recorded, but never gets into a table.

## Run it on your own data

The command always reads SICK. From Python you can pass another function that reads the data, such as the one from [your own data](data.md). This one keeps the records in memory:

```python
--8<-- "tests/usage/test_experiments.py:run"
```

The table has one line for every combination, with the average score, the score of every seed, and two references that need no neural network. With pairs this few, the scores mean nothing.
