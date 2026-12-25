# Tokens

A token has a **key**, which says what kind of thing it is, and a **value**, which says which one.

<!-- code: tests/usage/test_tokens.py:token-imports -->
```python
from caspr.core.tokens import Feature, Key, Token
```

<!-- code: tests/usage/test_tokens.py:create -->
```python
dutch = Token(language="dutch")

assert dutch.key == "language"
assert dutch.value == "dutch"
```

The name of the argument is the key. A token can also be written as a text, as in the thesis and in files:

<!-- code: tests/usage/test_tokens.py:text -->
```python
assert str(dutch) == "language:dutch"
assert Token("language:dutch") == dutch
```

For many tokens of one kind, fill in the key once with `Key`:

<!-- code: tests/usage/test_tokens.py:key -->
```python
language = Key("language")

assert language("dutch") == Token(language="dutch")
```

This also works for a key that can't be the name of an argument in Python, such as `Key("part of speech")`.

## Everything is a token

A letter in a text, a label to choose and a task to perform are all made like this. There are no other classes for them.

<!-- code: tests/usage/test_tokens.py:everything -->
```python
letter = Token(character="a")
label = Token(relation="entailment")
task = Token(task="entailment")
```

You don't have to announce a new key or value anywhere. `Token(weather="rain")` works as it is.

## Characters that look like syntax

Any text can be a value, also a colon. In a text the first colon splits, so nothing has to be escaped.

<!-- code: tests/usage/test_tokens.py:colon -->
```python
colon = Token(character=":")

assert Token("character::") == colon
```

## Mistakes

A token is one key with one value. Anything else is an error at once.

<!-- code: tests/usage/test_tokens.py:mistake -->
```python
with pytest.raises(ValueError, match="one key with one value"):
    Token(language="dutch", family="germanic")
with pytest.raises(ValueError, match="needs a key and a value, got 'language:'"):
    Token(language="")
```

Tokens can't be changed after they are made. Two tokens with the same key, value and features are equal, so they work in sets and as dictionary keys.

Next: [say what is known about a token](features.md).
