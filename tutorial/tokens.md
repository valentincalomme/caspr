# Tokens

A token has a **key**, which says what kind of thing it is, and a **value**, which says which one.

```python
--8<-- "tests/usage/test_tokens.py:token-imports"
```

```python
--8<-- "tests/usage/test_tokens.py:create"
```

`Token.of` reads a token the way it is written in the thesis. Both ways give the same token.

## Everything is a token

A letter in a text, a label to choose and a task to perform are all made like this. There are no other classes for them.

```python
--8<-- "tests/usage/test_tokens.py:everything"
```

You don't have to announce a new key or value anywhere. `Token.of("weather:rain")` works as it is.

## Characters that look like syntax

Only the first colon splits the text, so a colon can be a value too.

```python
--8<-- "tests/usage/test_tokens.py:colon"
```

## Mistakes

A token without a key or a value is an error at once.

```python
--8<-- "tests/usage/test_tokens.py:mistake"
```

Tokens can't be changed after they are made. Two tokens with the same key, value and features are equal, so they work in sets and as dictionary keys.

Next: [say what is known about a token](features.md).
