"""Tests of the whole chain, from text to prediction."""

import pytest
import torch

from caspr.core.vocabulary import Vocabulary
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.first_prediction import learn_by_heart, main, small_model
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge

EXAMPLES = ten_pairs(build=SegmentInput())
VOCABULARY = Vocabulary.of(token for example in EXAMPLES for token in example.request.tokens())
HINGE = RankingHinge(margin=0.2)


@pytest.mark.parametrize("seed", range(3))
def test_ten_examples_are_learned_by_heart(seed: int) -> None:
    """A model that can't do this has a mistake in it. Not a matter of one lucky seed."""
    model = small_model(VOCABULARY, seed=seed)
    assert learn_by_heart(model, EXAMPLES, VOCABULARY, objective=HINGE, max_steps=1000)
    predictor = Predictor(model=model, vocabulary=VOCABULARY)
    assert all(predictor.predict(example.request).answer == example.answer for example in EXAMPLES)


def test_the_same_seed_gives_the_same_weights() -> None:
    """Otherwise no run could be repeated."""
    models = [small_model(VOCABULARY, seed=1) for _ in range(2)]
    for model in models:
        learn_by_heart(model, EXAMPLES, VOCABULARY, objective=HINGE, max_steps=5)
    first, second = (model.state_dict() for model in models)
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_running_out_of_steps_is_reported() -> None:
    """Stopping early must not look like having learned everything."""
    model = small_model(VOCABULARY, seed=0)
    assert learn_by_heart(model, EXAMPLES, VOCABULARY, objective=HINGE, max_steps=1) is None


def test_the_script_prints_every_pair(capsys: pytest.CaptureFixture[str]) -> None:
    """One line about learning, and one per pair with its answer."""
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("no example gives any loss after")
    assert len(lines) == 11
    assert lines[1].startswith("a dog runs / an animal runs: entailment (should be entailment)")
