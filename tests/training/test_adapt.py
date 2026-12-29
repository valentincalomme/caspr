"""Tests of giving something new a place without training."""

from collections.abc import Sequence
from dataclasses import replace

import pytest
import torch
from torch import Tensor

from caspr.core.requests import Example, PlacedToken, Rank, Ranked, Target
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.segments import SegmentInput, Shown
from caspr.experiments.build import build_model
from caspr.experiments.settings import (
    AddedSettings,
    AttentionSettings,
    FeatureSettings,
    GatedSettings,
    ModelSettings,
    OneMerge,
    TransformerSettings,
    UngroupedSettings,
)
from caspr.model.identity import SymbolTable
from caspr.model.predictor import Predictor
from caspr.training.adapt import EDGE, place_by_average

GERMANIC = Token(family="germanic")
DUTCH = Token(language="dutch").has_property(GERMANIC)
ENGLISH, FRENCH = Token(language="english").has_property(GERMANIC), Token(language="french")
# German is similar to Dutch, which is similar to German: a loop that `Declare` has cut off
GERMAN = (
    Token(language="german")
    .has_property(GERMANIC)
    .similar_to(Token(language="dutch").similar_to(language="german"), weight=0.7)
    .similar_to(FRENCH, polarity=-0.5, weight=0.3)
)
AFRIKAANS = Token(language="afrikaans").similar_to(GERMAN)
KNOWN, NEW = (DUTCH, ENGLISH, FRENCH), (GERMAN, AFRIKAANS)


def which_language(text: str, right: Ranked | Rank, candidates: Sequence[Token]) -> Example:
    """Ask in which language a text is."""
    task = PlacedToken(token=Token(task="language"), start=0, end=len(text))
    given = SegmentInput()([Shown(token=Token(segment="text"), text=text)])
    return Example(input=given, targets=(Target(task=task, candidates=tuple(candidates), right=right),))


OLD = [
    which_language(text, Ranked(answer=answer), KNOWN)
    for text, answer in (("een hond", DUTCH), ("a dog", ENGLISH), ("un chien", FRENCH))
]
EXAMPLES = [
    which_language(text, Ranked(answer=answer), (*KNOWN, *NEW))
    for text, answer in (("ein hund", GERMAN), ("die katze", GERMAN), ("die hond", AFRIKAANS))
]


def predictor(merge: OneMerge) -> Predictor:
    """A model with random weights, also in the gates, that has only seen the old examples."""
    vocabulary = Vocabulary.of(token for example in OLD for token in example.tokens())
    model = ModelSettings(
        size=16,
        dropout=0.1,
        projection="tanh",
        segments="numbered",
        encoder=TransformerSettings(kind="transformer", layers=1, heads=2),
        reader=AttentionSettings(kind="attention", layers=1, heads=2),
    )
    built = build_model(FeatureSettings(size=12, levels=2, merge=merge, files={}), model, vocabulary, seed=0)
    for name, weight in built.merge.named_parameters() if isinstance(built.merge, torch.nn.Module) else ():
        if name.startswith("gates"):
            torch.nn.init.normal_(weight, std=0.3)
    return Predictor(model=built, vocabulary=vocabulary)


def weights(model: Predictor) -> dict[str, Tensor]:
    """A copy of every weight, and the table of embeddings apart from what was added to it."""
    return {name: weight.detach().clone() for name, weight in model.model.state_dict().items()}


@pytest.fixture(params=[GatedSettings(kind="gated"), UngroupedSettings(kind="ungrouped")], ids=lambda one: one.kind)
def trained(request: pytest.FixtureRequest) -> Predictor:
    """Both versions of the merge that are an average."""
    return predictor(request.param)


@pytest.mark.spec("ADAPT-1")
def test_something_new_can_be_chosen_right_away(trained: Predictor) -> None:
    """It gets a distance like any other candidate. The old answers keep theirs, with all weights as they were."""
    before, asked = weights(trained), [example.requests()[0] for example in OLD]
    distances = trained.predict_all(asked)
    more = [replace(request, candidates=(*request.candidates, GERMAN)) for request in asked]
    for old, new in zip(distances, trained.predict_all(more), strict=True):
        assert new.distances.keys() == {*old.distances, GERMAN}
        assert {token: new.distances[token] for token in KNOWN} == pytest.approx(old.distances)
    assert all(before[name].equal(weight) for name, weight in weights(trained).items())


@pytest.mark.spec("ADAPT-2")
def test_a_new_value_lies_on_the_average(trained: Predictor) -> None:
    """Of two examples and of one. Also with a loop through itself, a polarity, and a new value as its feature."""
    projections = trained.project_all([example.requests()[0] for example in EXAMPLES])
    assert place_by_average(trained, EXAMPLES) == [GERMAN, AFRIKAANS]
    vectors = trained.embedder.embed_all(NEW).detach()
    expected = torch.stack([projections[:2].mean(dim=0), projections[2]])
    torch.testing.assert_close(vectors[:, 6:], expected[:, 6:], atol=1e-4, rtol=0)
    assert not torch.allclose(vectors[:, :6], expected[:, :6], atol=1e-2)  # the half of the key


@pytest.mark.spec("ADAPT-3")
def test_placing_only_adds_rows(trained: Predictor) -> None:
    """One for each new answer. The other new things in the examples, such as letters, stay unknown."""
    before, size = weights(trained), len(trained.vocabulary)
    place_by_average(trained, [*OLD, *EXAMPLES])
    assert len(trained.vocabulary) == size + 2
    assert trained.vocabulary.knows(GERMAN)
    assert not trained.vocabulary.knows(Token(character="z"))
    for name, weight in weights(trained).items():
        assert before[name].equal(weight[: len(before[name])] if name == "merge.embedding.weight" else weight)


@pytest.mark.spec("ADAPT-4")
def test_an_average_at_the_edge_is_cut_off(trained: Predictor, monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise the embedding would be endless."""
    monkeypatch.setattr(trained, "project_all", lambda requests: torch.ones(len(requests), 12))
    place_by_average(trained, EXAMPLES[:1])
    vector = trained.embedder(GERMAN)
    torch.testing.assert_close(vector[6:], torch.full((6,), EDGE), atol=1e-4, rtol=0)


@pytest.mark.spec("ADAPT-5")
def test_nothing_new_is_an_error(trained: Predictor) -> None:
    """A rank has no answer, so it doesn't count either."""
    ranks = [which_language("ein hund", Rank(1), NEW)]
    with pytest.raises(ValueError, match="nothing to place"):
        place_by_average(trained, [*OLD, *ranks])


def test_the_added_version_can_not_place() -> None:
    """Scaling to length 1 mixes all numbers."""
    with pytest.raises(TypeError, match="AddedMerge is not an average"):
        place_by_average(predictor(AddedSettings(kind="added")), EXAMPLES)


def test_the_table_is_the_only_one(trained: Predictor) -> None:
    """If there were others, the new rows would be missing there."""
    assert sum(isinstance(module, SymbolTable) for module in trained.model.modules()) == 1
