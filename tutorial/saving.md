# Save and load

```python
--8<-- "tests/usage/test_saving.py:imports"
```

To load a model, the library has to build it again first. So a model that you want to keep is built from settings:

```python
--8<-- "tests/usage/test_saving.py:build"
```

Train `predictor.model` as in [training](training.md), or not, and save it. The file holds the weights, the vocabulary and the settings, so loading only needs the path.

```python
--8<-- "tests/usage/test_saving.py:save"
```

## Teach it something new

To train further, pass `loaded.model` and `loaded.vocabulary` to `Training`. The new examples can hold something that the model has never seen, such as a first text in Spanish:

```python
--8<-- "tests/usage/test_saving.py:something-new"
```

1. The first Spanish example uses the vector of an unknown language, so that one learns from it.
2. Right after that step, Spanish gets its own row in the table. It starts as a copy of the unknown one.
3. From the next Spanish example on, that row learns like any other.

A prediction adds nothing to the table.

A model with a part of your own, such as the open gates in [the model](model.md), can't be saved like this, because no settings describe that part.

## A checkpoint is something else

A checkpoint is for training that was broken off. It also holds the state of the optimizer and the sampler, and needs the same `Training` to go on. See [break off and continue](training.md#break-off-and-continue).

## After an experiment

Every finished run of an [experiment](experiments.md) keeps its model in `runs/models`, under the name of the run. The command prints the path, and `load_model` reads it.

Next: [use your own data](data.md).
