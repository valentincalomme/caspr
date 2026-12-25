# Features

A **feature** links a token to another token. The **role** says how the two are related.

<!-- code: tests/usage/test_tokens.py:feature -->
```python
germanic = Feature(role=Token.of("role:has_property"), token=Token.of("family:germanic"))
dutch = Token.of("language:dutch", germanic)

assert dutch.features == (germanic,)
```

Read it as: Dutch has the property of being Germanic. The role is a token as well, always with the key `role`.

Features are part of the token. Dutch with a feature is not equal to Dutch without one, although both are written in the same way.

<!-- code: tests/usage/test_tokens.py:equality -->
```python
germanic = Feature(role=Token.of("role:has_property"), token=Token.of("family:germanic"))

assert Token.of("language:dutch", germanic) != Token.of("language:dutch")
assert str(Token.of("language:dutch", germanic)) == str(Token.of("language:dutch"))
```

## Weight

A weight says how much a feature counts, compared with the others of its group. A group is all features with the same role and the same key. Here Dutch is more similar to German than to English:

<!-- code: tests/usage/test_tokens.py:weight -->
```python
similar_to = Token.of("role:similar_to")
dutch = Token.of(
    "language:dutch",
    Feature(role=similar_to, token=Token.of("language:german"), weight=0.8),
    Feature(role=similar_to, token=Token.of("language:english"), weight=0.5),
)
```

The vector of this group is a weighted average: (0.8 × German + 0.5 × English) / 1.3. So a weight has no effect on a feature that is alone in its group.

## Polarity

A polarity between -1 and 1 says whether something holds or its opposite does. Negative sentiment is still a sentiment, but the other way around:

<!-- code: tests/usage/test_tokens.py:polarity -->
```python
negative = Token.of(
    "sentiment:negative",
    Feature(role=Token.of("role:has_property"), token=Token.of("sentiment:positive"), polarity=-1.0),
)
```

Weight and polarity are 1 unless you say otherwise.

## Features of features

A feature points to a token, and that token can have features too.

<!-- code: tests/usage/test_tokens.py:nested -->
```python
indo_european = Feature(role=Token.of("role:part_of"), token=Token.of("family:indo_european"))
germanic = Token.of("family:germanic", indo_european)
dutch = Token.of("language:dutch", Feature(role=Token.of("role:has_property"), token=germanic))

assert dutch.features[0].token.features[0].token == Token.of("family:indo_european")
```

Following a feature once is called a **level**. Indo-European is two levels away from Dutch.

## What CASPr already knows

Describing every letter by hand would be tedious. The library comes with features for Latin letters, digits, punctuation, ten languages and their families.

<!-- code: tests/usage/test_tokens.py:source-imports -->
```python
from caspr.data.features import DeclaredFeatures, default_features, read_features, shuffle_features
```

<!-- code: tests/usage/test_tokens.py:defaults -->
```python
known = default_features()

assert [str(feature.token) for feature in known.features(Token.of("character:é"))] == [
    "symbol:letter",
    "script:latin",
    "letter:e",
    "case:lower",
    "accent:acute",
    "sound:vowel",
]
```

A token that isn't described has no features. That is not an error.

<!-- code: tests/usage/test_tokens.py:nothing-known -->
```python
assert default_features().features(Token.of("language:klingon")) == ()
```

## Your own features in a file

A TOML file has a list of features per token. A feature that is only a text has the role `has_property`. This is `frisian.toml`:

<!-- code: tests/usage/frisian.toml -->
```toml
"language:frisian" = [
  { role = "similar_to", token = "language:dutch", weight = 0.9 },
  "family:germanic",
]
```

<!-- code: tests/usage/test_tokens.py:read -->
```python
own = read_features(folder / "frisian.toml")

similar, family = own.features(Token.of("language:frisian"))
assert str(similar.token) == "language:dutch"
assert similar.weight == 0.9
assert str(family.token) == "family:germanic"
```

Combine it with what CASPr knows with `|`. If both describe the same token, the second one replaces the first one completely.

<!-- code: tests/usage/test_tokens.py:combine -->
```python
known = default_features() | own

assert known.features(Token.of("language:frisian")) == own.features(Token.of("language:frisian"))
assert known.features(Token.of("language:dutch")) == default_features().features(Token.of("language:dutch"))
```

## Your own features in Python

Use this if the facts come from a program or a database.

<!-- code: tests/usage/test_tokens.py:table -->
```python
vowel = Feature(role=Token.of("role:has_property"), token=Token.of("sound:vowel"))
vowels = DeclaredFeatures({Token.of(f"character:{letter}"): (vowel,) for letter in "aeiou"})

assert vowels.features(Token.of("character:a")) == (vowel,)
```

## Shuffled features, as a control

Does a model get better because the facts are right, or only because there are more numbers? To find out, give every token the features of another token with the same key.

<!-- code: tests/usage/test_tokens.py:shuffle -->
```python
known = default_features()
shuffled = shuffle_features(known, seed=0)

a = Token.of("character:a")
assert shuffled.features(a) != known.features(a)
```

Next: [ask something about a text](requests.md).
