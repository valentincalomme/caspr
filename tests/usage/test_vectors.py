"""Turning tokens into vectors. Shown in tutorial/vectors.md."""

import pytest

# --8<-- [start:imports]
import torch
from torch import Tensor

from caspr.core.requests import PlacedToken, Request
from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import UNKNOWN, Vocabulary
from caspr.data.features import Declare, default_features
from caspr.data.segments import Segment, SegmentInput
from caspr.model.batch import Batch, make_batch
from caspr.model.identity import IdentityMerge
from caspr.model.merge import GatedMerge, LearnedGates

# --8<-- [end:imports]


# --8<-- [start:request]
def which_language(text: str) -> Request:
    """Ask in which language a text is written."""
    placed = SegmentInput()([Segment(token=Token.of("segment:text"), text=text)])
    return Request(
        input=placed,
        task=PlacedToken(token=Token.of("task:language"), start=0, end=placed.length),
        candidates=(Token.of("language:dutch"), Token.of("language:german"), Token.of("language:finnish")),
    )


# --8<-- [end:request]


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


def test_vectors_without_features() -> None:
    """One vector per token, of length 1."""
    # --8<-- [start:identity]
    request = which_language("hallo")
    vocabulary = Vocabulary.of(request.tokens())
    batch = make_batch([request], vocabulary)

    torch.manual_seed(0)
    merge = IdentityMerge(symbols=len(vocabulary), size=64)
    vectors = merge(batch.candidates)[0]

    assert vectors.shape == (3, 64)
    assert torch.allclose(vectors.norm(dim=-1), torch.ones(3))
    # --8<-- [end:identity]
    # --8<-- [start:halves]
    dutch, german, _ = vectors
    key, value = slice(0, 32), slice(32, 64)
    assert torch.cosine_similarity(dutch[key], german[key], dim=0) > 0.999
    assert torch.cosine_similarity(dutch[value], german[value], dim=0) < 0.5
    # --8<-- [end:halves]


# --8<-- [start:language-vectors]
def language_vectors(declare: Declare) -> Tensor:
    """Return the vectors of Dutch, German and Finnish, before any training."""
    request = declare.request(which_language("hallo"))
    vocabulary = Vocabulary.of(request.tokens())
    batch = make_batch([request], vocabulary)

    torch.manual_seed(0)
    merge = GatedMerge(symbols=len(vocabulary), size=1024, levels=declare.levels, gates=LearnedGates(size=1024))
    vectors: Tensor = merge(batch.candidates)[0]
    return vectors


# --8<-- [end:language-vectors]


def test_features_bring_tokens_together() -> None:
    """Dutch and German share a family, and Finnish does not."""
    # --8<-- [start:together]
    dutch, german, finnish = language_vectors(Declare(levels=1))
    assert torch.dist(dutch, german) < torch.dist(dutch, finnish)

    plain_dutch, plain_german, _ = language_vectors(Declare(source=None, levels=1))
    assert torch.dist(dutch, german) < torch.dist(plain_dutch, plain_german)
    # --8<-- [end:together]


def test_a_polarity_turns_a_feature_around() -> None:
    """The opposite of positive ends up further from positive."""

    # --8<-- [start:polarity]
    def distance(polarity: float) -> float:
        positive = Token.of("sentiment:positive")
        feature = Feature(role=Token.of("role:has_property"), token=positive, polarity=polarity)
        batch, vocabulary = ask_about(positive, Token.of("sentiment:other", feature))

        torch.manual_seed(0)
        merge = GatedMerge(symbols=len(vocabulary), size=64, levels=1, gates=LearnedGates(size=64))
        one, other = merge(batch.candidates)[0]
        return torch.dist(one, other).item()

    assert distance(polarity=1.0) < distance(polarity=0.0) < distance(polarity=-1.0)
    # --8<-- [end:polarity]


# --8<-- [start:ask-about]
def ask_about(*tokens: Token) -> tuple[Batch, Vocabulary]:
    """Put tokens in a batch, as the candidates of a request."""
    text = SegmentInput()([Segment(token=Token.of("segment:text"), text="x")])
    task = PlacedToken(token=Token.of("task:any"), start=0, end=1)
    request = Request(input=text, task=task, candidates=tokens)
    vocabulary = Vocabulary.of(request.tokens())
    return make_batch([request], vocabulary), vocabulary


# --8<-- [end:ask-about]


def test_what_is_known_can_be_used_without_examples() -> None:
    """A character with features doesn't need to occur in training."""
    # --8<-- [start:known]
    in_training = which_language("hallo").tokens()
    vocabulary = Vocabulary.of([*in_training, *default_features().tokens()])

    assert vocabulary.value(Token.of("character:é"))
    # --8<-- [end:known]
