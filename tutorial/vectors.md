# Vectors

A model computes with vectors, so every token has to become one. This page follows that step by itself. For training and predicting you don't need to call it, because the model does.

<!-- code: tests/usage/test_vectors.py:imports -->
```python
import torch

from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.features import default_features
from caspr.model.embedder import TokenEmbedder
from caspr.model.identity import IdentityMerge
from caspr.model.merge import GatedMerge, LearnedGates
```

## Numbers first

A `Vocabulary` gives every key and every value a number. It is made from the tokens you are going to use.

<!-- code: tests/usage/test_vectors.py:vocabulary -->
```python
dutch, german = Token.of("language:dutch"), Token.of("language:german")
vocabulary = Vocabulary.of([dutch, german])

assert len(vocabulary) == 5  # "language", "dutch", "german", an unknown language and an unknown key
assert vocabulary.key(dutch) == vocabulary.key(german)
assert vocabulary.value(dutch) != vocabulary.value(german)
```

You can use any token, also one that is not in the vocabulary. A new value keeps its key, and has a number that says two things: which row it uses for now, such as that of an unknown language, and which unknown value it is. So two new values are never the same.

<!-- code: tests/usage/test_vectors.py:unknown -->
```python
vocabulary = Vocabulary.of([Token.of("character:a")])
new = Token.of("character:ß")  # not in the vocabulary

assert vocabulary.key(new) == vocabulary.key(Token.of("character:a"))
assert not vocabulary.knows(new)
assert vocabulary.value(new) != vocabulary.value(Token.of("character:ñ"))
```

## From a token to its vector

A `TokenEmbedder` takes a token and returns its vector. It looks up the embeddings of the key and the value in one table, and a **merge** combines them with the features. The simplest merge is `IdentityMerge`, for tokens without features.

<!-- code: tests/usage/test_vectors.py:identity -->
```python
dutch, german = Token.of("language:dutch"), Token.of("language:german")
vocabulary = Vocabulary.of([dutch, german])

torch.manual_seed(0)
embed = TokenEmbedder(merge=IdentityMerge(symbols=len(vocabulary), size=64), vocabulary=vocabulary)

assert embed(dutch).shape == (64,)
assert torch.isclose(embed(dutch).norm(), torch.tensor(1.0))
```

Half of the vector is the embedding of the key, the other half that of the value. Dutch and German are both languages, so they share the first half and differ in the second.

<!-- code: tests/usage/test_vectors.py:halves -->
```python
key, value = slice(0, 32), slice(32, 64)
assert torch.cosine_similarity(embed(dutch)[key], embed(german)[key], dim=0) > 0.999
assert torch.cosine_similarity(embed(dutch)[value], embed(german)[value], dim=0) < 0.5
```

For many tokens at once:

<!-- code: tests/usage/test_vectors.py:many -->
```python
assert embed.embed_all([dutch, german]).shape == (2, 64)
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

<!-- code: tests/usage/test_vectors.py:random-embedder -->
```python
def random_embedder(*tokens: Token) -> TokenEmbedder:
    """Make an embedder for these tokens, before any training."""
    vocabulary = Vocabulary.of(tokens)
    torch.manual_seed(0)
    merge = GatedMerge(symbols=len(vocabulary), size=1024, gates=LearnedGates(size=1024))
    return TokenEmbedder(merge=merge, vocabulary=vocabulary)
```

Features are optional. The same embedder takes a token with or without them, and gives another vector:

<!-- code: tests/usage/test_vectors.py:optional -->
```python
plain = Token.of("language:dutch")
dutch = Token.of("language:dutch", *default_features().features(plain))
embed = random_embedder(dutch)

assert embed(plain).shape == embed(dutch).shape
assert not torch.allclose(embed(plain), embed(dutch))
```

A token that is new to the model works too. Its vector is partly what all unknown languages share, and partly its own. In a trained model the shared part is the average of the languages it knows. What you declare gives it a better place. Frisian is similar to Dutch, so it ends up nearer to Dutch than Klingon does:

<!-- code: tests/usage/test_vectors.py:new -->
```python
klingon, frisian = Token.of("language:klingon"), Token.of("language:frisian")
assert not torch.allclose(embed(klingon), embed(frisian))

close_to_dutch = Feature(role=Token.of("role:similar_to"), token=dutch, weight=0.9)
described = Token.of("language:frisian", close_to_dutch)
assert torch.dist(embed(described), embed(dutch)) < torch.dist(embed(klingon), embed(dutch))
```

Dutch and German share a family, and all three languages share a script. This shows in the distances, before any training:

<!-- code: tests/usage/test_vectors.py:together -->
```python
plain = [Token.of(f"language:{name}") for name in ("dutch", "german", "finnish")]
known = default_features()
dutch, german, finnish = (Token.of(str(token), *known.features(token)) for token in plain)
embed = random_embedder(dutch, german, finnish)

assert torch.dist(embed(dutch), embed(german)) < torch.dist(embed(dutch), embed(finnish))
assert torch.dist(embed(dutch), embed(german)) < torch.dist(embed(plain[0]), embed(plain[1]))
```

The embeddings are still random here. With short vectors, chance can hide the effect, which is why this example uses 1,024 numbers.

## Polarity in a vector

A feature with polarity 1 pulls a token towards positive. With 0 only the key half counts, and with -1 the value half pushes away.

<!-- code: tests/usage/test_vectors.py:polarity -->
```python
def distance(polarity: float) -> float:
    positive = Token.of("sentiment:positive")
    feature = Feature(role=Token.of("role:has_property"), token=positive, polarity=polarity)
    other = Token.of("sentiment:other", feature)
    embed = random_embedder(positive, other)
    return torch.dist(embed(positive), embed(other)).item()

assert distance(polarity=1.0) < distance(polarity=0.0) < distance(polarity=-1.0)
```

## Known, but never seen

Features also help with a letter that never occurs in training. The model doesn't know this accented letter, but it does know the letter without its accent:

<!-- code: tests/usage/test_vectors.py:known -->
```python
known = default_features()
vocabulary = Vocabulary.of(Token.of(f"character:{x}", *known.features(Token.of(f"character:{x}"))) for x in "hello")

accented = Token.of("character:é")
assert not vocabulary.knows(accented)
assert any(vocabulary.knows(feature.token) for feature in known.features(accented))
```

Next: [put a model together](model.md).
