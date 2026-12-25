# Vectors

A model computes with vectors, so every token has to become one. This page follows that step by itself. For training and predicting you don't need to call it, because the model does.

```python
--8<-- "tests/usage/test_vectors.py:imports"
```

## Numbers first

A `Vocabulary` gives every key and every value a number. It is made from the tokens you are going to use.

```python
--8<-- "tests/usage/test_vectors.py:vocabulary"
```

A token outside the vocabulary is an error, unless you leave room for unknown values of that key.

```python
--8<-- "tests/usage/test_vectors.py:unknown"
```

## A token without features

We ask in which language a text is written, with three candidates:

```python
--8<-- "tests/usage/test_vectors.py:request"
```

`make_batch` turns requests into tensors, and a **merge** turns the tokens in them into vectors. The simplest one is `IdentityMerge`, for tokens without features.

```python
--8<-- "tests/usage/test_vectors.py:identity"
```

Half of the vector is the embedding of the key, the other half that of the value. Dutch and German are both languages, so they share the first half and differ in the second.

```python
--8<-- "tests/usage/test_vectors.py:halves"
```

## A token with features

`GatedMerge` adds the features. For every token it takes four steps:

1. Group the features by role and key.
2. Average every group by weight, with the polarity applied to the value half.
3. Multiply every average by its **gates**, numbers between 0 and 1 that say how much gets through. Before training they are all 0.5.
4. Add the results to the identity, and scale the sum to length 1.

```text
vector = normalize(identity + gates A × average A + gates B × average B + ...)
```

A worked example with small numbers is in [Section 3.2.5 of the thesis](https://github.com/valentincalomme/caspr/blob/main/paper/3-caspr.md#325-a-worked-example).

```python
--8<-- "tests/usage/test_vectors.py:language-vectors"
```

`levels` appears twice. `Declare` decides which features are on the tokens, and `GatedMerge` how far it follows them. Keep them equal, because nothing checks it.

Dutch and German share a family, and all three languages share a script. This shows in the distances, before any training:

```python
--8<-- "tests/usage/test_vectors.py:together"
```

The embeddings are still random here. With short vectors, chance can hide the effect, which is why this example uses 1,024 numbers.

## Polarity in a vector

This helper puts any tokens in a batch. A batch is made from requests, so the tokens go in as candidates.

```python
--8<-- "tests/usage/test_vectors.py:ask-about"
```

A feature with polarity 1 pulls a token towards positive. With 0 only the key half counts, and with -1 the value half pushes away.

```python
--8<-- "tests/usage/test_vectors.py:polarity"
```

## Known, but never seen

Add the tokens of a source to the vocabulary, and a letter that never occurs in training can still be used. Its value is new, but its features are not.

```python
--8<-- "tests/usage/test_vectors.py:known"
```

Next: [put a model together](model.md).
