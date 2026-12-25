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

You can use any token, also one that is not in the vocabulary. Every key has one number for what is **unknown** under it: an unknown language, an unknown character. A new value keeps its key and gets that number. A new key is an unknown concept.

```python
--8<-- "tests/usage/test_vectors.py:unknown"
```

## From a token to its vector

A `TokenEmbedder` takes a token and returns its vector. It looks up the embeddings of the key and the value in one table, and a **merge** combines them with the features. The simplest merge is `IdentityMerge`, for tokens without features.

```python
--8<-- "tests/usage/test_vectors.py:identity"
```

Half of the vector is the embedding of the key, the other half that of the value. Dutch and German are both languages, so they share the first half and differ in the second.

```python
--8<-- "tests/usage/test_vectors.py:halves"
```

For many tokens at once:

```python
--8<-- "tests/usage/test_vectors.py:many"
```

A trained model has one ready: `predictor.embedder`.

## A token with features

`GatedMerge` adds the features. For every token it takes four steps:

1. Group the features by role and key.
2. Average every group by weight, with the polarity applied to the value half.
3. Multiply every average by its **gates**, numbers between 0 and 1 that say how much gets through. Before training they are all 0.5.
4. Add the results to the identity, and scale the sum to length 1.

```text
vector = normalize(identity + gates A × average A + gates B × average B + ...)
```

The features are embedded in the same way, with their own features. So this is recursive: Indo-European becomes part of Germanic, and Germanic part of Dutch.

A worked example with small numbers is in [Section 3.2.5 of the thesis](https://github.com/valentincalomme/caspr/blob/main/paper/3-caspr.md#325-a-worked-example).

```python
--8<-- "tests/usage/test_vectors.py:random-embedder"
```

Features are optional. The same embedder takes a token with or without them, and gives another vector:

```python
--8<-- "tests/usage/test_vectors.py:optional"
```

A token that is new to the model works too. Without features, all new languages are the same. What you declare gives them a better place. Frisian is similar to Dutch, so it ends up nearer to Dutch than Klingon does:

```python
--8<-- "tests/usage/test_vectors.py:new"
```

Dutch and German share a family, and all three languages share a script. This shows in the distances, before any training:

```python
--8<-- "tests/usage/test_vectors.py:together"
```

The embeddings are still random here. With short vectors, chance can hide the effect, which is why this example uses 1,024 numbers.

## Polarity in a vector

A feature with polarity 1 pulls a token towards positive. With 0 only the key half counts, and with -1 the value half pushes away.

```python
--8<-- "tests/usage/test_vectors.py:polarity"
```

## Known, but never seen

Add the tokens of a source to the vocabulary, and a letter that never occurs in training can still be used. It then has a value and features that the model can look up.

```python
--8<-- "tests/usage/test_vectors.py:known"
```

Next: [put a model together](model.md).
