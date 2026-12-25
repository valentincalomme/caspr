# The model

A model has three parts, and each can be replaced.

| Part | What it does |
|---|---|
| **Merge** | Turns every token and its features into one vector |
| **Encoder** | Reads the text, without knowing the task |
| **Reader** | Lets the task read the encoded text. The result is the **projection** |

The answer is the candidate that is nearest to the projection.

```python
--8<-- "tests/usage/test_model.py:imports"
```

```python
--8<-- "tests/usage/test_model.py:build"
```

All parts need the same size.

## Prepare the examples

Declare the features first, and make the vocabulary after that, so that it contains the features too.

```python
--8<-- "tests/usage/test_model.py:examples"
```

## Ask something

A `Predictor` holds a model and its vocabulary. This model has random weights, so its answer is a guess.

```python
--8<-- "tests/usage/test_model.py:untrained"
```

A prediction has the distance to every candidate, and the answer is the smallest.

## Use your own part

Every part has a protocol: a class that says how the part is called, and nothing else. Anything that can be called in the same way fits, and doesn't have to inherit from something.

For example: do gates help at all? Compare them with gates that are always open.

```python
--8<-- "tests/usage/test_model.py:own-gates"
```

The same works for these:

| Protocol | In | Ready to use |
|---|---|---|
| `InputBuilder` | `caspr.data.segments` | `SegmentInput`, `LastSegmentInput` |
| `FeatureSource` | `caspr.data.features` | `DeclaredFeatures` |
| `Merge` | `caspr.model.identity` | `IdentityMerge`, `GatedMerge` |
| `Gates` | `caspr.model.merge` | `LearnedGates` |
| `Encoder` | `caspr.model.encoder` | `TransformerEncoder` |
| `Reader` | `caspr.model.reader` | `AttentionReader` |
| `Objective` | `caspr.objective.hinge` | `RankingHinge` |
| `StopRule` | `caspr.training.stopping` | `NothingLeftToLearn`, `MaxExamples`, `MaxCompute`, `MaxHours` |
| `Sampler` | `caspr.data.samplers` | `UniformSampler`, `SizeSampler`, `AdaptiveSampler` |

Next: [train it](training.md).
