"""Turning tokens into vectors. Shown in tutorial/vectors.md."""

# --8<-- [start:imports]
import torch

from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.features import default_features
from caspr.model.embedder import TokenEmbedder
from caspr.model.identity import IdentityMerge
from caspr.model.merge import GatedMerge, LearnedGates

# --8<-- [end:imports]


def test_give_every_symbol_a_number() -> None:
    """A vocabulary is made from tokens."""
    # --8<-- [start:vocabulary]
    dutch, german = Token(language="dutch"), Token(language="german")
    vocabulary = Vocabulary.of([dutch, german])

    assert len(vocabulary) == 5  # "language", "dutch", "german", an unknown language and an unknown key
    assert vocabulary.key(dutch) == vocabulary.key(german)
    assert vocabulary.value(dutch) != vocabulary.value(german)
    # --8<-- [end:vocabulary]


def test_a_new_value_is_never_an_error() -> None:
    """It keeps its key, and it is told apart from other new values."""
    # --8<-- [start:unknown]
    vocabulary = Vocabulary.of([Token(character="a")])
    new = Token(character="ß")  # not in the vocabulary

    assert vocabulary.key(new) == vocabulary.key(Token(character="a"))
    assert not vocabulary.knows(new)
    assert vocabulary.value(new) != vocabulary.value(Token(character="ñ"))
    # --8<-- [end:unknown]


def test_the_vector_of_a_token() -> None:
    """One token in, one vector of length 1 out."""
    # --8<-- [start:identity]
    dutch, german = Token(language="dutch"), Token(language="german")
    vocabulary = Vocabulary.of([dutch, german])

    torch.manual_seed(0)
    embed = TokenEmbedder(merge=IdentityMerge(symbols=len(vocabulary), size=64), vocabulary=vocabulary)

    assert embed(dutch).shape == (64,)
    assert torch.isclose(embed(dutch).norm(), torch.tensor(1.0))
    # --8<-- [end:identity]
    # --8<-- [start:halves]
    key, value = slice(0, 32), slice(32, 64)
    assert torch.cosine_similarity(embed(dutch)[key], embed(german)[key], dim=0) > 0.999
    assert torch.cosine_similarity(embed(dutch)[value], embed(german)[value], dim=0) < 0.5
    # --8<-- [end:halves]
    # --8<-- [start:many]
    assert embed.embed_all([dutch, german]).shape == (2, 64)
    # --8<-- [end:many]


# --8<-- [start:random-embedder]
def random_embedder(*tokens: Token) -> TokenEmbedder:
    """Make an embedder for these tokens, before any training."""
    vocabulary = Vocabulary.of(tokens)
    torch.manual_seed(0)
    merge = GatedMerge(symbols=len(vocabulary), size=1024, gates=LearnedGates(size=1024))
    return TokenEmbedder(merge=merge, vocabulary=vocabulary)


# --8<-- [end:random-embedder]


def test_a_token_with_and_without_features() -> None:
    """The same embedder takes both."""
    # --8<-- [start:optional]
    plain = Token(language="dutch")
    dutch = plain.with_features(default_features().features(plain))
    embed = random_embedder(dutch)

    assert embed(plain).shape == embed(dutch).shape
    assert not torch.allclose(embed(plain), embed(dutch))
    # --8<-- [end:optional]
    # --8<-- [start:new]
    klingon, frisian = Token(language="klingon"), Token(language="frisian")
    assert not torch.allclose(embed(klingon), embed(frisian))

    described = Token(language="frisian", features={"similar_to": Feature(dutch, weight=0.9)})
    assert torch.dist(embed(described), embed(dutch)) < torch.dist(embed(klingon), embed(dutch))
    # --8<-- [end:new]


def test_features_bring_tokens_together() -> None:
    """Dutch and German share a family, and Finnish does not."""
    # --8<-- [start:together]
    plain = [Token(language=name) for name in ("dutch", "german", "finnish")]
    known = default_features()
    dutch, german, finnish = (token.with_features(known.features(token)) for token in plain)
    embed = random_embedder(dutch, german, finnish)

    assert torch.dist(embed(dutch), embed(german)) < torch.dist(embed(dutch), embed(finnish))
    assert torch.dist(embed(dutch), embed(german)) < torch.dist(embed(plain[0]), embed(plain[1]))
    # --8<-- [end:together]


def test_a_polarity_turns_a_feature_around() -> None:
    """The opposite of positive ends up further from positive."""

    # --8<-- [start:polarity]
    def distance(polarity: float) -> float:
        positive = Token(sentiment="positive")
        other = Token(sentiment="other", features=Feature(positive, polarity=polarity))
        embed = random_embedder(positive, other)
        return torch.dist(embed(positive), embed(other)).item()

    assert distance(polarity=1.0) < distance(polarity=0.0) < distance(polarity=-1.0)
    # --8<-- [end:polarity]


def test_what_is_known_can_be_used_without_examples() -> None:
    """A character with features doesn't need to occur in training."""
    # --8<-- [start:known]
    known = default_features()
    vocabulary = Vocabulary.of(Token(character=x, features=known.features(Token(character=x))) for x in "hello")

    accented = Token(character="é")
    assert not vocabulary.knows(accented)
    assert any(vocabulary.knows(feature.token) for feature in known.features(accented))
    # --8<-- [end:known]
