"""Turning tokens into vectors. Shown in tutorial/vectors.md."""

import pytest

# --8<-- [start:imports]
import torch

from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import UNKNOWN, Vocabulary
from caspr.data.features import default_features
from caspr.model.embedder import TokenEmbedder
from caspr.model.identity import IdentityMerge
from caspr.model.merge import GatedMerge, LearnedGates

# --8<-- [end:imports]


def test_give_every_symbol_a_number() -> None:
    """A vocabulary is made from tokens."""
    # --8<-- [start:vocabulary]
    dutch, german = Token.of("language:dutch"), Token.of("language:german")
    vocabulary = Vocabulary.of([dutch, german])

    assert len(vocabulary) == 3  # "language", "dutch" and "german"
    assert vocabulary.key(dutch) == vocabulary.key(german)
    assert vocabulary.value(dutch) != vocabulary.value(german)
    # --8<-- [end:vocabulary]


def test_leave_room_for_unknown_characters() -> None:
    """Without it, a character that was never seen is an error."""
    # --8<-- [start:unknown]
    seen = Token.of("character:a")
    with pytest.raises(KeyError, match="'character:ß' is not in the vocabulary"):
        Vocabulary.of([seen]).value(Token.of("character:ß"))

    unknown = Token(key="character", value=UNKNOWN)
    vocabulary = Vocabulary.of([seen, unknown])
    assert vocabulary.value(Token.of("character:ß")) == vocabulary.value(unknown)
    # --8<-- [end:unknown]


def test_the_vector_of_a_token() -> None:
    """One token in, one vector of length 1 out."""
    # --8<-- [start:identity]
    dutch, german = Token.of("language:dutch"), Token.of("language:german")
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
    merge = GatedMerge(symbols=len(vocabulary), size=1024, levels=1, gates=LearnedGates(size=1024))
    return TokenEmbedder(merge=merge, vocabulary=vocabulary)


# --8<-- [end:random-embedder]


def test_a_token_with_and_without_features() -> None:
    """The same embedder takes both."""
    # --8<-- [start:optional]
    plain = Token.of("language:dutch")
    dutch = Token.of("language:dutch", *default_features().features(plain))
    embed = random_embedder(dutch)

    assert embed(plain).shape == embed(dutch).shape
    assert not torch.allclose(embed(plain), embed(dutch))
    # --8<-- [end:optional]


def test_features_bring_tokens_together() -> None:
    """Dutch and German share a family, and Finnish does not."""
    # --8<-- [start:together]
    plain = [Token.of(f"language:{name}") for name in ("dutch", "german", "finnish")]
    known = default_features()
    dutch, german, finnish = (Token.of(str(token), *known.features(token)) for token in plain)
    embed = random_embedder(dutch, german, finnish)

    assert torch.dist(embed(dutch), embed(german)) < torch.dist(embed(dutch), embed(finnish))
    assert torch.dist(embed(dutch), embed(german)) < torch.dist(embed(plain[0]), embed(plain[1]))
    # --8<-- [end:together]


def test_a_polarity_turns_a_feature_around() -> None:
    """The opposite of positive ends up further from positive."""

    # --8<-- [start:polarity]
    def distance(polarity: float) -> float:
        positive = Token.of("sentiment:positive")
        feature = Feature(role=Token.of("role:has_property"), token=positive, polarity=polarity)
        other = Token.of("sentiment:other", feature)
        embed = random_embedder(positive, other)
        return torch.dist(embed(positive), embed(other)).item()

    assert distance(polarity=1.0) < distance(polarity=0.0) < distance(polarity=-1.0)
    # --8<-- [end:polarity]


def test_what_is_known_can_be_used_without_examples() -> None:
    """A character with features doesn't need to occur in training."""
    # --8<-- [start:known]
    in_training = [Token.of(f"character:{letter}") for letter in "hallo"]
    vocabulary = Vocabulary.of([*in_training, *default_features().tokens()])

    assert vocabulary.value(Token.of("character:é"))
    # --8<-- [end:known]
