# Requests

A **request** has three parts: an input, a task placed on it, and the candidates to choose from.

```python
--8<-- "tests/usage/test_requests.py:imports"
```

## From text to input

Every character becomes a token, and a **segment** is a token that covers a whole text. Each one has a start and an end. The end is exclusive, as in Python.

```python
--8<-- "tests/usage/test_requests.py:segments"
```

You can also place the tokens yourself. This gives the same input:

```python
--8<-- "tests/usage/test_requests.py:by-hand"
```

With two texts, the second one goes on where the first one ends. The segments say which is which.

```python
--8<-- "tests/usage/test_requests.py:two-texts"
```

## Place a task

A **task** is a token on the text. Its start and end say what it is about, here the whole review.

```python
--8<-- "tests/usage/test_requests.py:request"
```

The task doesn't have to cover everything. This one is only about "bad sound", from character 11 to 20:

```python
--8<-- "tests/usage/test_requests.py:part"
```

The candidates are ordinary tokens, and every request brings its own. There is no fixed list of labels in the model.

## Add the right answer

An **example** is a request with its answer. That is what a model learns from.

```python
--8<-- "tests/usage/test_requests.py:example"
```

The answer has to be one of the candidates.

```python
--8<-- "tests/usage/test_requests.py:mistake"
```

## Entailment

For the running example the library has the request ready:

```python
--8<-- "tests/usage/test_requests.py:entailment"
```

## Declare what is known

So far the tokens in the request have no features. `Declare` looks them up for the input, the task and the candidates, and returns a new request. Without a source it uses what CASPr knows.

```python
--8<-- "tests/usage/test_requests.py:declare"
```

`levels` says how far features of features are followed. It also ends loops: Dutch is similar to German, and German to Dutch, so without a limit this would never stop. For your own features, pass `Declare(source=own, levels=1)`. With `None` as the source, the request stays as it was, so a version without features needs no other code:

```python
--8<-- "tests/usage/test_requests.py:declare-nothing"
```

`declare.example(example)` does the same for an example.

## The answer is never given away

If a task asks whether a letter is a vowel, the input must not say so. `Declare` leaves out every feature of the input that has the same key as a candidate.

```python
--8<-- "tests/usage/test_requests.py:hidden"
```

Next: [turn tokens into vectors](vectors.md).
