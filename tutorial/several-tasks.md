# Several tasks at once

One model can learn several tasks together. The model stays the same, because a task is only another token.

```python
--8<-- "tests/usage/test_several_tasks.py:imports"
```

## Tasks about words

A `Lexicon` has words, what they mean, and which meanings are broader than others. `few_words()` is a small one with nine concepts in English and Dutch. A `PairMaker` turns it into yes or no examples.

```python
--8<-- "tests/usage/test_several_tasks.py:word-pairs"
```

"Is this a translation?" and "is this a kind of that?" use the same code with another relation.

## Mix them

Put all examples in one list, one task after the other. A **sampler** decides how often each task is drawn.

```python
--8<-- "tests/usage/test_several_tasks.py:mix"
```

Pass this `course` to `Training` instead of `RoundsByLength`. With `UniformSampler`, both tasks get half of the 20 places:

```python
--8<-- "tests/usage/test_several_tasks.py:plan"
```

`SizeSampler` gives every example the same chance, so a large task is drawn more often.

## Draw more of what still changes

`AdaptiveSampler` keeps a few examples of every task apart, and looks at the answers after every round. A task whose answers still change is drawn more often. Here all answers on entailment changed, and none on translation:

```python
--8<-- "tests/usage/test_several_tasks.py:adaptive"
```

Every task keeps a minimum, here 0.33 of an equal share, so none is forgotten. `MixedTasks` calls `observe` for you during training.

Next: [run an experiment](experiments.md).
