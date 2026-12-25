"""Tests of the whole chain, from text to prediction."""

import pytest

from caspr.core.tokens import Feature, Token
from caspr.data.features import Declare, DeclaredFeatures
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.first_prediction import learn_by_heart, main
from caspr.experiments.settings import GatedSettings, IdentitySettings

EXAMPLES = ten_pairs(build=SegmentInput())


@pytest.mark.parametrize("seed", range(3))
def test_ten_examples_are_learned_by_heart(seed: int) -> None:
    """A model that can't do this has a mistake in it. Not a matter of one lucky seed."""
    predictor, outcome = learn_by_heart(EXAMPLES, merge=IdentitySettings(kind="identity"), seed=seed, rounds=300)
    assert outcome.reason == "nothing left to learn"
    assert all(predictor.predict(example.request).answer == example.answer for example in EXAMPLES)


def test_a_model_with_features_learns_them_too() -> None:
    """Letters say whether they are vowels, and vowels are sounds. No example gives any loss in the end."""
    has_property = Token.of("role:has_property")
    vowel, sound = Token.of("letter:vowel"), Token.of("kind:sound")
    source = DeclaredFeatures(
        {Token(key="character", value=letter): (Feature(role=has_property, token=vowel),) for letter in "aeiou"}
        | {vowel: (Feature(role=Token.of("role:is_a"), token=sound),)}
    )
    examples = [Declare(source=source, levels=2).example(example) for example in EXAMPLES]
    _, outcome = learn_by_heart(examples, merge=GatedSettings(kind="gated", levels=2), seed=0, rounds=300)
    assert outcome.reason == "nothing left to learn"


def test_the_script_prints_every_pair(capsys: pytest.CaptureFixture[str]) -> None:
    """One line about learning, and one per pair with its answer."""
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("for: nothing left to learn")
    assert len(lines) == 11
    assert lines[1].startswith("a dog runs / an animal runs: entailment (should be entailment)")
