"""Tests of the merge of a token and its features."""

from collections.abc import Sequence

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor

from caspr.core.requests import Input, PlacedToken, Request
from caspr.core.tokens import Feature, Key, Token, read_token
from caspr.core.vocabulary import Symbol, Vocabulary
from caspr.model.batch import TokenIds, make_batch
from caspr.model.identity import IdentityMerge
from caspr.model.merge import GatedMerge, LearnedGates

SIZE = 16
GERMAN, ENGLISH, LATIN = (read_token(text) for text in ("language:german", "language:english", "script:latin"))
GERMANIC, INDO_EUROPEAN = Token(family="germanic"), Token(family="indo_european")


def feature(role: str, token: Token, *, polarity: float = 1.0, weight: float = 1.0) -> Feature:
    """Write a feature on one line."""
    return Feature(role=Token(role=role), token=token, polarity=polarity, weight=weight)


def dutch(*features: Feature) -> Token:
    """The token of the worked example, with these features."""
    return Token(language="dutch", features=features)


VOCABULARY = Vocabulary.of(
    dutch(*(feature(role, token) for token in (GERMAN, ENGLISH, LATIN, GERMANIC, INDO_EUROPEAN)))
    for role in ("has_property", "similar_to", "part_of")
)


def ids(*tokens: Token, vocabulary: Vocabulary = VOCABULARY) -> TokenIds:
    """One row of tokens, as a batch holds them."""
    placed = tuple(PlacedToken(token=token, start=i, end=i + 1) for i, token in enumerate(tokens))
    request = Request(input=Input(tokens=placed), task=placed[0], candidates=(GERMAN, ENGLISH))
    return make_batch([request], vocabulary).inputs


def merge_with(*, seed: int = 0) -> GatedMerge:
    """A merge with random weights, also in the gates."""
    torch.manual_seed(seed)
    gates = LearnedGates(size=SIZE)
    torch.nn.init.normal_(gates.linear.weight)
    return GatedMerge(symbols=len(VOCABULARY), size=SIZE, gates=gates)


def merged(*tokens: Token) -> Tensor:
    """The vectors of these tokens, always from the same random weights."""
    vectors: Tensor = merge_with()(ids(*tokens))[0].detach()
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

    merge = GatedMerge(symbols=len(vocabulary), size=4, gates=given_gates)
    for symbol, vector in numbers.items():
        token_of_symbol = Key(symbol.key)(symbol.name)
        number = vocabulary.key(Key(symbol.name)("x")) if symbol.key == "concept" else None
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
    assert same(merged(dutch(*features)).norm(dim=-1), torch.ones(1))


@pytest.mark.spec("MERGE-3")
def test_without_features_only_the_identity_is_left() -> None:
    """The version without features in experiment A is the same model with nothing declared."""
    merge, identity = merge_with(), IdentityMerge(symbols=len(VOCABULARY), size=SIZE)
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

    merge = GatedMerge(symbols=len(VOCABULARY), size=SIZE, gates=open_gates)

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

    merge = GatedMerge(symbols=len(VOCABULARY), size=SIZE, gates=watched)
    for token in (
        dutch(feature("similar_to", GERMAN)),
        Token(language="english", features=feature("similar_to", dutch(), polarity=-1)),
        dutch(feature("part_of", GERMAN)),
        dutch(feature("similar_to", LATIN)),
        Token(script="latin", features=feature("similar_to", GERMAN)),
    ):
        merge(ids(token))
    assert torch.equal(seen[0], seen[1])
    assert not any(same(seen[0], other) for other in seen[2:])


@pytest.mark.spec("MERGE-9")
def test_new_gates_are_half_open() -> None:
    """No kind of relation has an advantage before anything was learned."""
    embeddings = torch.randn(3, 5, SIZE // 2)
    assert torch.equal(LearnedGates(size=SIZE)(*embeddings), torch.full((5, SIZE), 0.5))


def by_recursion(merge: GatedMerge, token: Token) -> Tensor:
    """The equation of 3.2.3, with every feature embedded in the same way as the token itself.

    It ends at a token without features, which is its plain identity, as in the worked example of 3.2.5.
    """

    def symbol(number: int) -> Tensor:
        embedding: Tensor = merge.embedding.weight[number]
        return embedding

    key = symbol(VOCABULARY.key(token))
    total = torch.cat([key, symbol(VOCABULARY.value(token))])
    groups: dict[tuple[Token, str], list[Feature]] = {}
    for one in token.features:
        groups.setdefault((one.role, one.token.key), []).append(one)
    for (role, _), members in groups.items():
        average = torch.zeros(SIZE)
        for one in members:
            polarity = torch.tensor([1.0, one.polarity]).repeat_interleave(SIZE // 2)
            average = average + one.weight * polarity * by_recursion(merge, one.token)
        kind = symbol(VOCABULARY.value(role))[None], symbol(VOCABULARY.key(members[0].token))[None]
        total = total + merge.gates(key[None], *kind)[0] * average / sum(one.weight for one in members)
    return total / total.norm() if token.features else total


@pytest.mark.spec("MERGE-10", "MERGE-12")
@given(first=FEATURES, second=FEATURES)
def test_features_are_embedded_like_the_token_itself(first: Sequence[Feature], second: Sequence[Feature]) -> None:
    """The merge gives what plain recursion gives, whatever else is in the batch."""
    family = Token(family="germanic", features=first)
    deep, flat = dutch(feature("has_property", family), *second), dutch(*second)
    vectors = merged(deep, flat, GERMAN)
    for vector, token in zip(vectors, (deep, flat, GERMAN), strict=True):
        expected = by_recursion(merge_with(), token).detach()
        assert same(vector, expected / expected.norm())


@pytest.mark.spec("MERGE-12")
def test_a_deep_fact_reaches_the_token() -> None:
    """What is known about Indo-European changes the vector of Dutch, three features away."""

    def token(*known: Feature) -> Token:
        root = Token(family="indo_european", features=known)
        return dutch(feature("has_property", Token(family="germanic", features=feature("part_of", root))))

    assert not same(merged(token()), merged(token(feature("has_property", LATIN))))


@pytest.mark.spec("MERGE-11")
def test_a_loop_that_was_cut_off_is_no_problem() -> None:
    """Dutch is similar to German, which is similar to Dutch."""
    german = Token(language="german", features=feature("similar_to", dutch(feature("similar_to", GERMAN))))
    vectors = merged(dutch(feature("similar_to", german)), german)
    assert vectors.isfinite().all()
    assert not same(vectors[0], vectors[1])


def test_gradients_reach_everything() -> None:
    """The gates and the embeddings of tokens, features and roles can all be learned."""
    merge = merge_with()
    merge(ids(dutch(feature("similar_to", GERMAN), feature("has_property", LATIN))))[0, 0, 0].backward()
    gates = merge.gates
    assert isinstance(gates, LearnedGates)
    assert gates.linear.weight.grad is not None
    assert gates.linear.weight.grad.abs().sum() > 0
    assert merge.embedding.weight.grad is not None
    touched = merge.embedding.weight.grad.abs().sum(dim=-1) > 0
    symbols = [VOCABULARY.value(token) for token in (dutch(), GERMAN, LATIN, Token(role="similar_to"))]
    assert touched[symbols].all()
