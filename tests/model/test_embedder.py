"""Tests of turning one token into a vector."""

import pytest
import torch
from torch import Tensor

from caspr.core.requests import Input, PlacedToken, Request
from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import TokenIds, make_batch
from caspr.model.embedder import TokenEmbedder
from caspr.model.merge import GatedMerge, LearnedGates

GERMANIC = Feature(role=Token(role="has_property"), token=Token(family="germanic"))
DUTCH, PLAIN, LETTER = Token(language="dutch", features=GERMANIC), Token(language="dutch"), Token(character="a")
VOCABULARY = Vocabulary.of([DUTCH, LETTER])


@pytest.fixture
def merge() -> GatedMerge:
    """A merge with random embeddings."""
    return GatedMerge(symbols=len(VOCABULARY), size=16, gates=LearnedGates(size=16))


@pytest.mark.spec("EMBEDDER-1")
def test_a_token_gives_one_vector(merge: GatedMerge) -> None:
    """Features are never needed, but they do make a difference."""
    embed = TokenEmbedder(merge=merge, vocabulary=VOCABULARY)
    assert embed(DUTCH).shape == embed(PLAIN).shape == (16,)
    assert not torch.allclose(embed(DUTCH), embed(PLAIN))


@pytest.mark.spec("EMBEDDER-2")
def test_it_is_the_vector_that_the_model_uses(merge: GatedMerge) -> None:
    """Wherever the token stands in a request."""
    placed = PlacedToken(token=DUTCH, start=0, end=1)
    batch = make_batch([Request(input=Input(tokens=(placed,)), task=placed, candidates=(LETTER, DUTCH))], VOCABULARY)
    vector = TokenEmbedder(merge=merge, vocabulary=VOCABULARY)(DUTCH)
    for used in (merge(batch.inputs)[0, 0], merge(batch.asked.tasks)[0, 0], merge(batch.asked.candidates)[0, 1]):
        assert torch.allclose(vector, used)


@pytest.mark.spec("EMBEDDER-3")
def test_many_tokens_at_once(merge: GatedMerge) -> None:
    """In the same order, also with a token twice."""
    embed, tokens = TokenEmbedder(merge=merge, vocabulary=VOCABULARY), [DUTCH, LETTER, PLAIN, DUTCH]
    assert torch.allclose(embed.embed_all(tokens), torch.stack([embed(token) for token in tokens]))


@pytest.mark.spec("EMBEDDER-4")
def test_a_new_token_gives_a_vector_too(merge: GatedMerge) -> None:
    """Two new ones differ, and what is known about one makes a difference too."""
    embed = TokenEmbedder(merge=merge, vocabulary=VOCABULARY)
    frisian, described = Token(language="frisian"), Token(language="frisian", features=GERMANIC)
    assert not torch.allclose(embed(frisian), embed(Token(language="klingon")))
    assert not torch.allclose(embed(frisian), embed(described))
    assert not torch.allclose(embed(described), embed(DUTCH))


def test_any_merge_fits() -> None:
    """Also one that is only a function, without weights."""

    def numbers(tokens: TokenIds, /) -> Tensor:
        return tokens.values[tokens.where][..., None]

    assert TokenEmbedder(merge=numbers, vocabulary=VOCABULARY)(LETTER).tolist() == [VOCABULARY.value(LETTER)]
