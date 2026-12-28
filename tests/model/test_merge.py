"""Tests of the merge of a token and its features."""

from collections.abc import Sequence

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor

from caspr.core.requests import Input, PlacedToken, Request
from caspr.core.tokens import Feature, Key, Token, Weighted
from caspr.core.vocabulary import Symbol, Vocabulary
from caspr.model.batch import TokenIds, make_batch
from caspr.model.identity import identities
from caspr.model.merge import AddedMerge, ClosingGates, GatedMerge, LearnedGates, UngroupedMerge

SIZE = 16
GERMAN, ENGLISH, LATIN = (Token(text) for text in ("language:german", "language:english", "script:latin"))
GERMANIC, INDO_EUROPEAN = Token(family="germanic"), Token(family="indo_european")


def feature(role: str, token: Token, *, polarity: float = 1.0, weight: float = 1.0) -> Weighted:
    """Write a feature on one line."""
    return Weighted(Feature(role=Token(role=role), token=token, polarity=polarity), weight)


def dutch(*features: Weighted) -> Token:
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

    def given_gates(_: Tensor, roles: Tensor, feature_keys: Tensor, /) -> Tensor:
        """Give the gates of the table: A for the family, B for the similar languages, and those of Dutch itself."""
        family, itself = feature_keys[:, 1:] == 1, (roles == merge.itself).all(dim=1, keepdim=True)
        a, b, own = torch.tensor([[0.1, 0.5, 0.9, 0.5], [0.1, 0.5, 0.8, 0.1], [0.8, 0.5, 0.1, 0.4]])
        return torch.where(itself, own, torch.where(family, a, b))

    merge = GatedMerge(symbols=len(vocabulary), size=4, gates=given_gates)
    for symbol, vector in numbers.items():
        token_of_symbol = Key(symbol.key)(symbol.name)
        number = vocabulary.key(Key(symbol.name)("x")) if symbol.key == "concept" else None
        row = vocabulary.value(token_of_symbol) if number is None else number
        merge.embedding.weight.data[row] = torch.tensor(vector)
    vector = merge(ids(token, vocabulary=vocabulary))[0, 0]
    torch.testing.assert_close(vector, torch.tensor([0.72, 0.32, 0.60, 0.31]), atol=0.005, rtol=0)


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
def test_every_number_stays_in_range(features: Sequence[Weighted]) -> None:
    """Whatever is declared, a vector stays in the same space as all others."""
    assert merged(dutch(*features)).abs().max() < 1


def with_these_gates(token_gate: Tensor, *group_gates: Tensor) -> GatedMerge:
    """A merge in which the token and its groups, in the order of their declaration, get these gates."""

    def given_gates(token_keys: Tensor, roles: Tensor, _: Tensor, /) -> Tensor:
        if torch.equal(roles, merge.itself.expand_as(roles)):
            return token_gate.expand(len(token_keys), SIZE)
        return torch.stack(group_gates)

    merge = GatedMerge(symbols=len(VOCABULARY), size=SIZE, gates=given_gates)
    return merge


@pytest.mark.spec("MERGE-13")
def test_a_token_that_its_features_explain_does_not_change() -> None:
    """Neither feature is equal to Dutch, but their average by gates is. So nothing new was declared."""
    torch.manual_seed(0)
    own, first, second = torch.rand(3, SIZE) + 0.1
    merge = with_these_gates(own, first, second)
    features = feature("has_property", GERMANIC), feature("has_property", LATIN)
    rows = merge.embedding.weight.data
    plain, family, script = (
        torch.cat([rows[VOCABULARY.key(token)], rows[VOCABULARY.value(token)]]) for token in (dutch(), GERMANIC, LATIN)
    )
    combined = (first * family + second * script) / (first + second)
    rows[VOCABULARY.key(dutch())], rows[VOCABULARY.value(dutch())] = combined.chunk(2)
    assert not same(combined, plain)
    explained, alone = merge(ids(dutch(*features), dutch()))[0]
    assert same(explained, alone)
    rows[VOCABULARY.value(GERMANIC)] += 1
    assert not same(*merge(ids(dutch(*features), dutch()))[0])


@pytest.mark.spec("MERGE-14")
@given(features=st.lists(st.sampled_from([GERMAN, ENGLISH, LATIN, GERMANIC]), min_size=1, unique=True))
def test_the_result_lies_between_its_sources(features: Sequence[Token]) -> None:
    """One feature or many, no number gets lower or higher than in the token and its features."""
    result, *sources = merged(dutch(*(feature("similar_to", one) for one in features)), dutch(), *features)
    assert (result <= torch.stack(sources).amax(dim=0) + 1e-5).all()
    assert (result >= torch.stack(sources).amin(dim=0) - 1e-5).all()


@pytest.mark.spec("MERGE-16")
def test_only_shares_of_gates_count() -> None:
    """Three times every gate of one number changes nothing. Three times one gate does."""
    torch.manual_seed(0)
    own, first, second = torch.rand(3, SIZE) + 0.1
    token = dutch(feature("has_property", GERMANIC), feature("has_property", LATIN))
    times = torch.ones(SIZE)
    times[3] = 3

    def result(*gates: Tensor) -> Tensor:
        torch.manual_seed(0)
        vector: Tensor = with_these_gates(*gates)(ids(token))[0, 0]
        return vector

    before = result(own, first, second)
    assert same(result(own * times, first * times, second * times), before)
    changed = (result(own, first * times, second) - before).abs() > 1e-5
    assert changed.nonzero().flatten().tolist() == [3]


@pytest.mark.spec("MERGE-3")
def test_without_features_only_the_identity_is_left() -> None:
    """The version without features in experiment A is the same model with nothing declared."""
    merge, tokens = merge_with(), ids(dutch(), LATIN, dutch())
    assert torch.equal(merge(tokens), identities(merge.embedding, tokens).tanh()[tokens.where])


@pytest.mark.spec("MERGE-4")
@given(features=FEATURES, data=st.data())
def test_the_order_of_features_does_not_matter(features: Sequence[Weighted], data: st.DataObject) -> None:
    """Features are a set of facts, not a list."""
    shuffled = data.draw(st.permutations(features))
    assert same(merged(dutch(*features)), merged(dutch(*shuffled)))


@pytest.mark.spec("MERGE-5")
def test_a_polarity_leaves_the_key_half_alone() -> None:
    """A negative sentiment is still a sentiment. With equal gates, only the value half is multiplied."""

    def equal_gates(token_keys: Tensor, _: Tensor, __: Tensor, /) -> Tensor:
        return torch.ones(len(token_keys), SIZE)

    merge = GatedMerge(symbols=len(VOCABULARY), size=SIZE, gates=equal_gates)

    def expected(polarity: float) -> Tensor:
        """Halfway between the identity and the feature, of which only the second half gets the polarity."""
        identity = torch.cat([merge.embedding(table.keys), merge.embedding(table.values)], dim=-1)
        own, other = identity[table.where[0, 0]], identity[table.where[0, 1]]
        key_half, value_half = other.chunk(2)
        return ((own + torch.cat([key_half, polarity * value_half])) / 2).tanh()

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
        gates = learned(token_keys, roles, feature_keys)
        if not torch.equal(roles, merge.itself.expand_as(roles)):  # those of the token itself have their own test
            seen.append(gates)
        return gates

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


@pytest.mark.spec("MERGE-15")
def test_the_gates_of_the_token_depend_on_its_key() -> None:
    """Dutch and English share theirs. A script has others, and so has a language as a feature of a language."""
    merge = merge_with()
    dutch_key, english_key, script_key = (
        merge.embedding.weight[VOCABULARY.key(token)][None] for token in (dutch(), ENGLISH, LATIN)
    )
    role = merge.embedding.weight[VOCABULARY.value(Token(role="similar_to"))][None]
    own = merge.gates(dutch_key, merge.itself, dutch_key)
    assert torch.equal(own, merge.gates(english_key, merge.itself, english_key))
    assert not same(own, merge.gates(script_key, merge.itself, script_key))
    assert not same(own, merge.gates(dutch_key, role, dutch_key))


@pytest.mark.spec("MERGE-9")
def test_new_gates_are_equal() -> None:
    """No kind of relation has an advantage before anything was learned."""
    embeddings = torch.randn(3, 5, SIZE // 2)
    assert torch.equal(LearnedGates(size=SIZE)(*embeddings), torch.ones(5, SIZE))


def by_recursion(merge: GatedMerge, token: Token) -> Tensor:
    """The equation of 3.2.3, with every feature embedded in the same way as the token itself.

    It ends at a token without features, which is its plain identity, as in the worked example of 3.2.5.
    """

    def symbol(number: int) -> Tensor:
        embedding: Tensor = merge.embedding.weight[number]
        return embedding

    key = symbol(VOCABULARY.key(token))
    own = merge.gates(key[None], merge.itself, key[None])[0]
    total, gates = own * torch.cat([key, symbol(VOCABULARY.value(token))]), own
    groups: dict[tuple[Token, str], list[Weighted]] = {}
    for one in token.features:
        groups.setdefault((one.feature.role, one.feature.token.key), []).append(one)
    for (role, _), members in groups.items():
        average = torch.zeros(SIZE)
        for one in members:
            polarity = torch.tensor([1.0, one.feature.polarity]).repeat_interleave(SIZE // 2)
            average = average + one.weight * polarity * by_recursion(merge, one.feature.token)
        kind = symbol(VOCABULARY.value(role))[None], symbol(VOCABULARY.key(members[0].feature.token))[None]
        gate = merge.gates(key[None], *kind)[0]
        total = total + gate * average / sum(one.weight for one in members)
        gates = gates + gate
    return total / gates


@pytest.mark.spec("MERGE-10", "MERGE-12")
@given(first=FEATURES, second=FEATURES)
def test_features_are_embedded_like_the_token_itself(first: Sequence[Weighted], second: Sequence[Weighted]) -> None:
    """The merge gives what plain recursion gives, whatever else is in the batch."""
    family = Token(family="germanic", features=first)
    deep, flat = dutch(feature("has_property", family), *second), dutch(*second)
    vectors = merged(deep, flat, GERMAN)
    for vector, token in zip(vectors, (deep, flat, GERMAN), strict=True):
        assert same(vector, by_recursion(merge_with(), token).detach().tanh())


@pytest.mark.spec("MERGE-12")
def test_a_deep_fact_reaches_the_token() -> None:
    """What is known about Indo-European changes the vector of Dutch, three features away."""

    def token(*known: Weighted) -> Token:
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
    merge(ids(dutch(feature("similar_to", GERMAN), feature("has_property", LATIN))))[0, 0].sum().backward()
    gates = merge.gates
    assert isinstance(gates, LearnedGates)
    assert gates.linear.weight.grad is not None
    assert merge.itself.grad is not None
    assert gates.linear.weight.grad.abs().sum() > 0
    assert merge.embedding.weight.grad is not None
    touched = merge.embedding.weight.grad.abs().sum(dim=-1) > 0
    symbols = [VOCABULARY.value(token) for token in (dutch(), GERMAN, LATIN, Token(role="similar_to"))]
    assert touched[symbols].all()


type AnyMerge = GatedMerge | UngroupedMerge | AddedMerge


def version(kind: type[AnyMerge]) -> AnyMerge:
    """One version of the merge, with random weights that are the same every time."""
    torch.manual_seed(0)
    gates = (ClosingGates if kind is AddedMerge else LearnedGates)(size=SIZE)
    torch.nn.init.normal_(gates.linear.weight)
    return kind(symbols=len(VOCABULARY), size=SIZE, gates=gates)


@pytest.mark.spec("MERGE-17")
@pytest.mark.parametrize("kind", [GatedMerge, UngroupedMerge, AddedMerge])
@given(features=FEATURES, data=st.data())
def test_every_version_keeps_the_same_promises(
    kind: type[AnyMerge], features: Sequence[Weighted], data: st.DataObject
) -> None:
    """In range, in any order, whatever else is in the batch, and with everything that is known about a feature."""
    merge, order = version(kind), data.draw(st.permutations(features))
    first, second, plain = merge(ids(dutch(*features), dutch(*order), dutch()))[0]
    assert first.abs().max() <= 1
    assert same(first, second)
    assert same(first, merge(ids(dutch(*features)))[0, 0])
    assert same(plain, merge(ids(dutch()))[0, 0])
    family = Token(family="germanic", features=feature("part_of", INDO_EUROPEAN))
    deep, flat = merge(ids(*(dutch(*features, feature("has_property", one)) for one in (family, GERMANIC))))[0]
    assert not same(deep, flat)


@pytest.mark.spec("MERGE-18")
def test_without_groups_roles_and_keys_make_no_difference() -> None:
    """There is one average over all features. The merge with groups does tell them apart."""
    tokens = [
        dutch(feature(role, GERMAN), feature("similar_to", ENGLISH), feature("similar_to", LATIN, weight=2))
        for role in ("similar_to", "part_of")
    ]
    assert same(*version(UngroupedMerge)(ids(*tokens))[0])
    assert not same(*version(GatedMerge)(ids(*tokens))[0])
    heavier = dutch(feature("similar_to", GERMAN, weight=5), feature("has_property", LATIN))
    lighter = dutch(feature("similar_to", GERMAN), feature("has_property", LATIN))
    assert not same(*version(UngroupedMerge)(ids(heavier, lighter))[0])


@pytest.mark.spec("MERGE-19")
def test_the_added_version_scales_to_length_one() -> None:
    """Half of a feature is added at the start, because every gate is half open."""
    merge = AddedMerge(symbols=len(VOCABULARY), size=SIZE, gates=ClosingGates(size=SIZE))
    own, latin, described = merge(ids(dutch(), LATIN, dutch(feature("has_property", LATIN))))[0]
    assert same(described, torch.nn.functional.normalize(own + latin / 2, dim=0))
    assert torch.linalg.vector_norm(own).item() == pytest.approx(1)
