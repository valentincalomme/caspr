# Your own data

```python
--8<-- "tests/usage/test_experiments.py:data-imports"
```

These sentences are made up, and stand for whatever you have.

```python
--8<-- "tests/usage/test_experiments.py:pairs"
```

A `Pair` holds two sentences and the answer. Its `Origin` says where it comes from, so that every example can be traced back.

```python
--8<-- "tests/usage/test_experiments.py:dataset"
```

`split_by_text` divides the pairs over training, development and test. Pairs that share a sentence stay together, so no sentence is in two splits.

```python
--8<-- "tests/usage/test_experiments.py:splits"
```

If all pairs are connected through shared sentences, they all go to training. That happens with the ten pairs of the earlier pages.

## From pairs to examples

```python
--8<-- "tests/usage/test_experiments.py:to-examples"
```

From here on it is the same as in [training](training.md): declare features, make a vocabulary, train.

`dataset.report()` counts the pairs per language, split and answer, and what was dropped with the reason.

Next: [train on several tasks at once](several-tasks.md).
