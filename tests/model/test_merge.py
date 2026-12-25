"""Tests of the merge of a token and its features."""

from collections.abc import Sequence

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor

from caspr.core.requests import Input, PlacedToken, Request
from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import Symbol, Vocabulary
from caspr.model.batch import TokenIds, make_batch
from caspr.model.identity import IdentityMerge
from caspr.model.merge import GatedMerge, LearnedGates

SIZE = 16
GERMAN, ENGLISH, LATIN = (Token.of(text) for text in ("language:german", "language:english", "script:latin"))
GERMANIC, INDO_EUROPEAN = Token.of("family:germanic"), Token.of("family:indo_european")


def feature(role: str, token: Token, *, polarity: float = 1.0, weight: float = 1.0) -> Feature:
    """Write a feature on one line."""
    return Feature(role=Token.of(f"role:{role}"), token=token, polarity=polarity, weight=weight)


def dutch(*features: Feature) -> Token:
    """The token of the worked example, with these features."""
    return Token.of("language:dutch", *features)


VOCABULARY = Vocabulary.of(
    dutch(*(feature(role, token) for token in (GERMAN, ENGLISH, LATIN, GERMANIC, INDO_EUROPEAN)))
    for role in ("has_property", "similar_to", "part_of")
)


def ids(*tokens: Token, vocabulary: Vocabulary = VOCABULARY) -> TokenIds:
    """One row of tokens, as a batch holds them."""
    placed = tuple(PlacedToken(token=token, start=i, end=i + 1) for i, token in enumerate(tokens))
    request = Request(input=Input(tokens=placed), task=placed[0], candidates=(GERMAN, ENGLISH))
    return make_batch([request], vocabulary).inputs


def merge_with(*, levels: int = 1, seed: int = 0) -> GatedMerge:
    """A merge with random weights, also in the gates."""
    torch.manual_seed(seed)
    gates = LearnedGates(size=SIZE)
    torch.nn.init.normal_(gates.linear.weight)
    return GatedMerge(symbols=len(VOCABULARY), size=SIZE, levels=levels, gates=gates)


def merged(*tokens: Token, levels: int = 1) -> Tensor:
    """The vectors of these tokens, always from the same random weights."""
    vectors: Tensor = merge_with(levels=levels)(ids(*tokens))[0].detach()
    return vectors


def same(first: Tensor, second: Tensor) -> bool:
    """Equal, apart from rounding."""
    return torch.allclose(first, second, atol=1e-5)


@pytest.mark.spec("MERGE-1")
def test_the_worked_example_of_the_thesis() -> None:
    """The table of 3.2.5. Its first two numbers come from the key and the last two from the value."""
    token = dutch(
        feature("has_property", GERMANIC),
        feature("similar_to", GERMAN, weight=0.8),
        feature("similar_to", ENGLISH, weight=0.5),
    )
    vocabulary = Vocabulary.of([token])
    numbers = {
        Symbol("concept", "language"): (1.0, 0.0),
        Symbol("concept", "family"): (0.0, 1.0),
        Symbol("language", "dutch"): (0.6, 0.2),
        Symbol("family", "germanic"): (0.8, 0.4),
        Symbol("language", "german"): (0.9, 0.1),
        Symbol("language", "english"): (0.1, 0.9),
    }

    def given_gates(_: Tensor, __: Tensor, feature_keys: Tensor, /) -> Tensor:
        """Give the gates of the table: A for the family, B for the similar languages."""
        family = torch.equal(feature_keys[0], torch.tensor([0.0, 1.0]))
        rows = [[0.1, 0.5, 0.9, 0.5], [0.1, 0.5, 0.8, 0.1]]
        return torch.tensor(rows if family else rows[::-1])

    merge = GatedMerge(symbols=len(vocabulary), size=4, levels=1, gates=given_gates)
    for symbol, vector in numbers.items():
        token_of_symbol = Token(key=symbol.key, value=symbol.name)
        number = vocabulary.key(Token(key=symbol.name, value="x")) if symbol.key == "concept" else None
        row = vocabulary.value(token_of_symbol) if number is None else number
        merge.embedding.weight.data[row] = torch.tensor(vector)
    vector = merge(ids(token, vocabulary=vocabulary))[0, 0]
    torch.testing.assert_close(vector, torch.tensor([0.50, 0.23, 0.81, 0.20]), atol=0.005, rtol=0)


FEATURES = st.lists(
    st.builds(
        feature,
        st.sampled_from(["has_property", "similar_to"]),
        st.sampled_from([GERMAN, ENGLISH, LATIN, GERMANIC]),
        polarity=st.floats(-1, 1),
        weight=st.floats(0.1, 10),
    ),
    max_size=6,
)


@pytest.mark.spec("MERGE-2")
@given(features=FEATURES)
def test_every_vector_has_length_one(features: Sequence[Feature]) -> None:
    """Tokens with many features don't win by being longer."""
    assert same(merged(dutch(*features), levels=2).norm(dim=-1), torch.ones(1))


@pytest.mark.spec("MERGE-3")
@pytest.mark.parametrize("levels", [1, 2])
def test_without_features_only_the_identity_is_left(levels: int) -> None:
    """The version without features in experiment A is the same model with nothing declared."""
    merge, identity = merge_with(levels=levels), IdentityMerge(symbols=len(VOCABULARY), size=SIZE)
    identity.embedding = merge.embedding
    tokens = ids(dutch(), LATIN, dutch())
    assert torch.equal(merge(tokens), identity(tokens))


@pytest.mark.spec("MERGE-4")
@given(features=FEATURES, data=st.data())
def test_the_order_of_features_does_not_matter(features: Sequence[Feature], data: st.DataObject) -> None:
    """Features are a set of facts, not a list."""
    shuffled = data.draw(st.permutations(features))
    assert same(merged(dutch(*features)), merged(dutch(*shuffled)))


@pytest.mark.spec("MERGE-5")
def test_a_polarity_leaves_the_key_half_alone() -> None:
    """A negative sentiment is still a sentiment. With all gates open, only the value half is multiplied."""

    def open_gates(token_keys: Tensor, _: Tensor, __: Tensor, /) -> Tensor:
        return torch.ones(len(token_keys), SIZE)

    merge = GatedMerge(symbols=len(VOCABULARY), size=SIZE, levels=1, gates=open_gates)

    def expected(polarity: float) -> Tensor:
        """The identity plus the feature, of which only the second half gets the polarity."""
        identity = torch.cat([merge.embedding(table.keys), merge.embedding(table.values)], dim=-1)
        own, other = identity[table.where[0, 0]], identity[table.where[0, 1]]
        key_half, value_half = other.chunk(2)
        return torch.nn.functional.normalize(own + torch.cat([key_half, polarity * value_half]), dim=-1)

    for polarity in (-1.0, 0.0, 0.3):
        table = ids(dutch(feature("has_property", LATIN, polarity=polarity)), LATIN)
        assert same(merge(table)[0, 0], expected(polarity))


@pytest.mark.spec("MERGE-6")
@given(weight=st.floats(0.01, 100), polarity=st.floats(-1, 1))
def test_a_weight_alone_has_no_effect(weight: float, polarity: float) -> None:
    """There is nothing to compare it with, while a polarity still counts."""
    alone = dutch(feature("similar_to", GERMAN, weight=weight, polarity=polarity), feature("has_property", LATIN))
    plain = dutch(feature("similar_to", GERMAN, polarity=polarity), feature("has_property", LATIN))
    assert same(merged(alone), merged(plain))


@pytest.mark.spec("MERGE-7")
def test_weights_do_not_reach_other_groups() -> None:
    """Ten times the weight on every similar language changes nothing, for them or for the script."""

    def token(times: float) -> Token:
        return dutch(
            feature("similar_to", GERMAN, weight=0.8 * times),
            feature("similar_to", ENGLISH, weight=0.5 * times),
            feature("has_property", LATIN, weight=0.1),
        )

    assert same(merged(token(1)), merged(token(10)))
    other = dutch(feature("similar_to", GERMAN, weight=5), feature("similar_to", ENGLISH, weight=0.5))
    assert not same(merged(other), merged(dutch(*token(1).features[:2])))


@pytest.mark.spec("MERGE-8")
def test_gates_see_kinds_only() -> None:
    """Another language with another similar language uses the same gates. Another role or key does not."""
    seen: list[Tensor] = []
    learned = merge_with().gates

    def watched(token_keys: Tensor, roles: Tensor, feature_keys: Tensor, /) -> Tensor:
        seen.append(learned(token_keys, roles, feature_keys))
        return seen[-1]

    merge = GatedMerge(symbols=len(VOCABULARY), size=SIZE, levels=1, gates=watched)
    for token in (
        dutch(feature("similar_to", GERMAN)),
        Token.of("language:english", feature("similar_to", dutch(), polarity=-1)),
        dutch(feature("part_of", GERMAN)),
        dutch(feature("similar_to", LATIN)),
        Token.of("script:latin", feature("similar_to", GERMAN)),
    ):
        merge(ids(token))
    assert torch.equal(seen[0], seen[1])
    assert not any(same(seen[0], other) for other in seen[2:])


@pytest.mark.spec("MERGE-9")
def test_new_gates_are_half_open() -> None:
    """No kind of relation has an advantage before anything was learned."""
    embeddings = torch.randn(3, 5, SIZE // 2)
    assert torch.equal(LearnedGates(size=SIZE)(*embeddings), torch.full((5, SIZE), 0.5))


@pytest.mark.spec("MERGE-10")
def test_levels_say_how_far_facts_travel() -> None:
    """That Germanic is Indo-European reaches Dutch in two levels, and what is known about that in three."""

    def token(*, second: bool, third: bool) -> Token:
        root = Token.of("family:indo_european", *[feature("has_property", LATIN)] * third)
        family = Token.of("family:germanic", *[feature("part_of", root)] * second)
        return dutch(feature("has_property", family))

    bare, two, three = token(second=False, third=False), token(second=True, third=False), token(second=True, third=True)
    assert same(merged(bare), merged(two))
    assert not same(merged(bare, levels=2), merged(two, levels=2))
    assert same(merged(two, levels=2), merged(three, levels=2))
    assert not same(merged(two, levels=3), merged(three, levels=3))


@pytest.mark.spec("MERGE-11")
def test_a_loop_is_no_problem() -> None:
    """Dutch is similar to German, which is similar to Dutch. Each level only reads the one before."""
    german = Token.of("language:german", feature("similar_to", dutch(feature("similar_to", GERMAN))))
    vectors = merged(dutch(feature("similar_to", german)), german, levels=2)
    assert vectors.isfinite().all()
    assert not same(vectors[0], vectors[1])


def test_gradients_reach_everything() -> None:
    """The gates and the embeddings of tokens, features and roles can all be learned."""
    merge = merge_with(levels=2)
    merge(ids(dutch(feature("similar_to", GERMAN), feature("has_property", LATIN))))[0, 0, 0].backward()
    gates = merge.gates
    assert isinstance(gates, LearnedGates)
    assert gates.linear.weight.grad is not None
    assert gates.linear.weight.grad.abs().sum() > 0
    assert merge.embedding.weight.grad is not None
    touched = merge.embedding.weight.grad.abs().sum(dim=-1) > 0
    symbols = [VOCABULARY.value(token) for token in (dutch(), GERMAN, LATIN, Token.of("role:similar_to"))]
    assert touched[symbols].all()


def test_a_merge_without_levels_is_refused() -> None:
    """It would ignore every feature."""
    with pytest.raises(ValueError, match="at least one level"):
        GatedMerge(symbols=5, size=4, levels=0, gates=LearnedGates(size=4))
