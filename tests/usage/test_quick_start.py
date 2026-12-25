"""The shortest way from sentences to an answer. Shown in tutorial/index.md."""

# --8<-- [start:imports]
from caspr.data.entailment import ENTAILMENT
from caspr.data.features import Declare
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.first_prediction import learn_by_heart
from caspr.experiments.settings import GatedSettings

# --8<-- [end:imports]


def test_learn_ten_pairs_and_ask_one() -> None:
    """Learn by heart that "a dog runs" entails "an animal runs"."""
    # --8<-- [start:learn]
    declare = Declare(levels=1)
    examples = [declare.example(example) for example in ten_pairs(build=SegmentInput())]
    predictor, _ = learn_by_heart(examples, merge=GatedSettings(kind="gated", levels=1), seed=0, rounds=300)

    a_dog_runs = examples[0]
    assert predictor.predict(a_dog_runs.request).answer == ENTAILMENT
    # --8<-- [end:learn]
