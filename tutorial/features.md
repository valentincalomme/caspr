# Features

A **feature** links a token to another token. The **role** says how the two are related.

<!-- code: tests/usage/test_tokens.py:feature -->
```python
dutch = Token(language="dutch").has_property(family="germanic")

[(germanic, _)] = dutch.features
assert germanic.role == Token(role="has_property")
assert germanic.token == Token(family="germanic")
```

Read it as: Dutch has the property of being Germanic. The role is a token as well, always with the key `role`.

Add as many as you like. `has_property`, `is_a`, `part_of` and `similar_to` have a method of their own, and `feature` takes any other role:

<!-- code: tests/usage/test_tokens.py:several -->
```python
dutch = (
    Token(language="dutch")
    .has_property(family="germanic")
    .has_property(script="latin")
    .similar_to(language="german")
    .feature("borrows_from", language="french")
)
```

Every method returns a new token, and leaves the old one as it was. What a feature points to can be a key with its value, as here, or a text such as `"language:german"`, or a token that you already have.

The general way is a dictionary from roles to tokens. It gives the same token:

<!-- code: tests/usage/test_tokens.py:dictionary -->
```python
same = Token(
    language="dutch",
    features={
        "has_property": ["family:germanic", "script:latin"],
        "similar_to": "language:german",
        "borrows_from": "language:french",
    },
)

assert same == dutch
```

Features are part of the token. Dutch with a feature is not equal to Dutch without one, although both are written in the same way.

<!-- code: tests/usage/test_tokens.py:equality -->
```python
plain = Token(language="dutch")
described = plain.has_property(family="germanic")

assert described != plain
assert str(described) == str(plain)
```

## Weight

A weight says how much a feature counts, compared with the others of its group. A group is all features with the same role and the same key. Here Dutch is more similar to German than to English:

<!-- code: tests/usage/test_tokens.py:weight -->
```python
dutch = Token(language="dutch").similar_to(language="german", weight=0.8).similar_to(language="english", weight=0.5)
```

The vector of this group is a weighted average: (0.8 × German + 0.5 × English) / 1.3. So a weight has no effect on a feature that is alone in its group.

## Polarity

A polarity between -1 and 1 says whether something holds or its opposite does. Negative sentiment is still a sentiment, but the other way around:

<!-- code: tests/usage/test_tokens.py:polarity -->
```python
negative = Token(sentiment="negative").has_property(sentiment="positive", polarity=-1)
```

Weight and polarity are 1 unless you say otherwise. In a dictionary, wrap the token in `Feature` for a polarity, and put a weight beside it: `(Feature(Token(language="german"), polarity=-1), 0.8)`.

## Features of features

A feature points to a token, and that token can have features too.

<!-- code: tests/usage/test_tokens.py:nested -->
```python
germanic = Token(family="germanic").part_of(family="indo_european")
dutch = Token(language="dutch").has_property(germanic)

assert dutch.features[0].feature.token.features[0].feature.token == Token(family="indo_european")
```

Following a feature once is called a **level**. Indo-European is two levels away from Dutch.

## What CASPr already knows

Describing every letter by hand would be tedious. The library comes with features for Latin letters, digits, punctuation, ten languages and their families.

<!-- code: tests/usage/test_tokens.py:source-imports -->
```python
from caspr.core.serialize import deserialize, serialize
from caspr.data.features import Declare, DeclaredFeatures, default_features, read_features, shuffle_features
```

<!-- code: tests/usage/test_tokens.py:defaults -->
```python
known = default_features()

assert [str(feature.token) for feature, _ in known.features(Token(character="é"))] == [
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
assert default_features().features(Token(language="klingon")) == ()
```

## Looked up, or written out

These descriptions work like tables that point to each other. German is described once, and "Dutch is similar to German" only points to it. When features are [declared on a request](requests.md), the pointers are followed. With two levels, Dutch also gets what is known about German.

**If something is not in a table, be explicit.** There is nothing to look up then, so a token holds only what you write. Describe the tokens that it points to as well:

<!-- code: tests/usage/test_tokens.py:explicit -->
```python
dutch = Token(language="dutch").similar_to(language="german")
assert dutch.features[0].feature.token.features == ()  # only the name of German

german = Token(language="german").has_property(family="germanic")
dutch = Token(language="dutch").similar_to(german)
assert dutch.features[0].feature.token.features == german.features
```

The model gives a prediction either way. It just knows less.

## The same token, written to a file

Printed as a text, a token is only its key and value. The features are left out, because the text is a name. To write the features down, use a TOML file. Take this token:

<!-- code: tests/usage/test_tokens.py:in-code -->
```python
germanic = Token(family="germanic").part_of(family="indo_european")
dutch = Token(language="dutch").similar_to(language="german", weight=0.8).has_property(germanic)
```

In a file it looks like this:

<!-- code: tests/usage/dutch.toml -->
```toml
"language:dutch" = [
  { role = "similar_to", token = "language:german", weight = 0.8 },
  "family:germanic",
]
"family:germanic" = [
  { role = "part_of", token = "family:indo_european" },
]
```

- The name of the token comes first, then the list of its features.
- A feature says its role, the name of the token it points to, and a weight or a polarity if that isn't 1.
- A feature with the role `has_property` can be only the name.
- A token inside a token becomes an entry of its own. Dutch only names Germanic, and what is known about Germanic is written once, however many languages point to it.

Read back, the table holds the same features:

<!-- code: tests/usage/test_tokens.py:same-in-file -->
```python
table = read_features(folder / "dutch.toml")

(to_german, _), (to_germanic, _) = table.features(dutch)
assert to_german == dutch.features[0].feature
assert to_germanic.token == Token(family="germanic")  # only the name, as in the file
assert table.features(to_germanic.token) == germanic.features  # from its own entry
```

## A token written out in full

A file spreads what is known about Dutch over several entries. To see all of it in one place, look the token up and write it out:

<!-- code: tests/usage/test_tokens.py:looked-up -->
```python
declare = Declare(source=read_features(folder / "dutch.toml"), levels=2)
dutch = declare.token(Token(language="dutch"))
```

<!-- code: tests/usage/test_tokens.py:serialize -->
```python
assert serialize(dutch, levels=2) == {
    "token": "language:dutch",
    "features": [
        {"role": "similar_to", "token": "language:german", "weight": 0.8},
        {
            "role": "has_property",
            "token": "family:germanic",
            "features": [{"role": "part_of", "token": "family:indo_european"}],
        },
    ],
}
```

Every feature stands inside the token it belongs to, down to a maximum depth: `levels`. What lies deeper is left out. That also ends a loop, such as Dutch that is similar to German and German to Dutch. The result is plain data, so `json.dumps` can write it.

With 0 levels only the name is left. `deserialize` makes the token again from what was written:

<!-- code: tests/usage/test_tokens.py:levels -->
```python
assert serialize(dutch, levels=0) == {"token": "language:dutch"}
assert deserialize(serialize(dutch, levels=2)) == dutch
```

## Your own features in a file

Describe something new in the same form. This is `frisian.toml`, with a language that CASPr doesn't know yet:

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

(similar, weight), (family, _) = own.features(Token(language="frisian"))
assert str(similar.token) == "language:dutch"
assert weight == 0.9
assert str(family.token) == "family:germanic"
```

Combine it with what CASPr knows with `|`. If both describe the same token, the second one replaces the first one completely.

<!-- code: tests/usage/test_tokens.py:combine -->
```python
known = default_features() | own

assert known.features(Token(language="frisian")) == own.features(Token(language="frisian"))
assert known.features(Token(language="dutch")) == default_features().features(Token(language="dutch"))
```

## Your own features in Python

Use this if the facts come from a program or a database.

<!-- code: tests/usage/test_tokens.py:table -->
```python
vowel = Feature(Token(sound="vowel"))
vowels = DeclaredFeatures({Token(character=letter): (vowel,) for letter in "aeiou"})

assert vowels.features(Token(character="a")) == ((vowel, 1),)
```

## Shuffled features, as a control

Does a model get better because the facts are right, or only because there are more numbers? To find out, give every token the features of another token with the same key.

<!-- code: tests/usage/test_tokens.py:shuffle -->
```python
known = default_features()
shuffled = shuffle_features(known, seed=0)

a = Token(character="a")
assert shuffled.features(a) != known.features(a)
```

## What the words of a text mean

A character says little about meaning. So a word can get a token of its own, `segment:word`, which covers its characters and says what the word means. What that is a kind of is a feature of the concept.

<!-- code: tests/usage/test_tokens.py:words-imports -->
```python
from caspr.core.requests import PlacedToken, Request
from caspr.data.segments import SegmentInput, Shown
from caspr.data.words import WordSpans
```

<!-- code: tests/usage/test_tokens.py:words -->
```python
meanings = DeclaredFeatures({Token("english:guitar"): {"means": "concept:guitar"}})
concepts = DeclaredFeatures({Token("concept:guitar"): {"is_a": "concept:instrument"}})
declare = Declare(source=concepts, levels=2, words=WordSpans(known=meanings))

text = Shown(token=Token(segment="text").has_property(language="english"), text="a guitar")
candidates = (Token(answer="yes"), Token(answer="no"))
task = PlacedToken(token=Token(task="about_music"), start=0, end=8)
request = Request(input=SegmentInput()([text]), task=task, candidates=candidates)
a, guitar = declare.request(request).input.tokens[-2:]

assert (a.start, a.end, a.token) == (0, 1, Token(segment="word"))
assert (guitar.start, guitar.end) == (2, 8)
assert serialize(guitar.token, levels=2) == {
    "token": "segment:word",
    "features": [
        {
            "role": "means",
            "token": "concept:guitar",
            "features": [{"role": "is_a", "token": "concept:instrument"}],
        }
    ],
}
```

- A word is written with its language, as in `english:guitar`, because the same letters can mean something else in another language. Without a language on the text, no meaning is declared.
- A word without a certain meaning still gets its token, without features, as "a" does here.

In an experiment, `words = "certain"` in the part `features` takes the meanings from WordNet. Few words have one that is certain: see `specs/data/words.md`.

Next: [ask something about a text](requests.md).
