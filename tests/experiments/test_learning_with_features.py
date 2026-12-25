"""Features, their merge and the rest of the model work together."""

import torch

from caspr.core.tokens import Feature, Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.features import Declare, DeclaredFeatures
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.experiments.first_prediction import learn_by_heart
from caspr.model.caspr import CasprModel
from caspr.model.encoder import TransformerEncoder
from caspr.model.merge import GatedMerge, LearnedGates
from caspr.model.reader import AttentionReader
from caspr.objective.hinge import RankingHinge


def test_a_model_with_features_learns_ten_pairs_by_heart() -> None:
    """Letters say whether they are vowels, and vowels are sounds. No example gives any loss in the end."""
    has_property = Token.of("role:has_property")
    vowel, sound = Token.of("letter:vowel"), Token.of("kind:sound")
    source = DeclaredFeatures(
        {Token(key="character", value=letter): (Feature(role=has_property, token=vowel),) for letter in "aeiou"}
        | {vowel: (Feature(role=Token.of("role:is_a"), token=sound),)}
    )
    examples = [Declare(source=source, levels=2).example(example) for example in ten_pairs(build=SegmentInput())]
    vocabulary = Vocabulary.of(token for example in examples for token in example.request.tokens())
    torch.manual_seed(0)
    model = CasprModel(
        merge=GatedMerge(symbols=len(vocabulary), size=64, levels=2, gates=LearnedGates(size=64)),
        encoder=TransformerEncoder(size=64, layers=2, heads=4, dropout=0.0),
        reader=AttentionReader(size=64, layers=1, heads=4, dropout=0.0),
    )
    steps = learn_by_heart(model, examples, vocabulary, objective=RankingHinge(margin=0.2), max_steps=1000)
    assert steps is not None
