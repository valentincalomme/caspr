# Features

A **feature** links a token to another token. The **role** says how the two are related.

```python
--8<-- "tests/usage/test_tokens.py:feature"
```

Read it as: Dutch has the property of being Germanic. The role is a token as well, always with the key `role`.

Features are part of the token. Dutch with a feature is not equal to Dutch without one, although both are written in the same way.

```python
--8<-- "tests/usage/test_tokens.py:equality"
```

## Weight

A weight says how much a feature counts, compared with the others of its group. A group is all features with the same role and the same key. Here Dutch is more similar to German than to English:

```python
--8<-- "tests/usage/test_tokens.py:weight"
```

The vector of this group is a weighted average: (0.8 × German + 0.5 × English) / 1.3. So a weight has no effect on a feature that is alone in its group.

## Polarity

A polarity between -1 and 1 says whether something holds or its opposite does. Negative sentiment is still a sentiment, but the other way around:

```python
--8<-- "tests/usage/test_tokens.py:polarity"
```

Weight and polarity are 1 unless you say otherwise.

## Features of features

A feature points to a token, and that token can have features too.

```python
--8<-- "tests/usage/test_tokens.py:nested"
```

Following a feature once is called a **level**. Indo-European is two levels away from Dutch.

## What CASPr already knows

Describing every letter by hand would be tedious. The library comes with features for Latin letters, digits, punctuation, ten languages and their families.

```python
--8<-- "tests/usage/test_tokens.py:source-imports"
```

```python
--8<-- "tests/usage/test_tokens.py:defaults"
```

A token that isn't described has no features. That is not an error.

```python
--8<-- "tests/usage/test_tokens.py:nothing-known"
```

## Your own features in a file

A TOML file has a list of features per token. A feature that is only a text has the role `has_property`. This is `frisian.toml`:

```toml
--8<-- "tests/usage/frisian.toml"
```

```python
--8<-- "tests/usage/test_tokens.py:read"
```

Combine it with what CASPr knows with `|`. If both describe the same token, the second one replaces the first one completely.

```python
--8<-- "tests/usage/test_tokens.py:combine"
```

## Your own features in Python

Use this if the facts come from a program or a database.

```python
--8<-- "tests/usage/test_tokens.py:table"
```

## Shuffled features, as a control

Does a model get better because the facts are right, or only because there are more numbers? To find out, give every token the features of another token with the same key.

```python
--8<-- "tests/usage/test_tokens.py:shuffle"
```

Next: [ask something about a text](requests.md).
