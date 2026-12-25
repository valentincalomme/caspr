"""Turns names in the settings into parts. The only place that knows which name belongs to which class."""

from collections.abc import Sequence

import torch

from caspr.core.vocabulary import Vocabulary
from caspr.data.segments import InputBuilder, LastSegmentInput, SegmentInput
from caspr.experiments.settings import DataSettings, GatedSettings, LimitSettings, ModelSettings, NothingLeftSettings
from caspr.model.caspr import CasprModel
from caspr.model.encoder import TransformerEncoder
from caspr.model.identity import IdentityMerge, Merge
from caspr.model.merge import GatedMerge, LearnedGates
from caspr.model.reader import AttentionReader
from caspr.training.stopping import MaxCompute, MaxExamples, MaxHours, NothingLeftToLearn, StopRule


def build_input(settings: DataSettings) -> InputBuilder:
    """Choose how the texts of an example become one input."""
    return SegmentInput() if settings.segments == "all" else LastSegmentInput()


def build_model(settings: ModelSettings, vocabulary: Vocabulary, *, seed: int) -> CasprModel:
    """Build a model with random weights."""
    torch.manual_seed(seed)
    size, heads, dropout = settings.size, settings.heads, settings.dropout
    return CasprModel(
        merge=_merge(settings, symbols=len(vocabulary)),
        encoder=TransformerEncoder(size=size, layers=settings.layers, heads=heads, dropout=dropout),
        reader=AttentionReader(size=size, layers=settings.reader_layers, heads=heads, dropout=dropout),
    )


def _merge(settings: ModelSettings, *, symbols: int) -> Merge:
    if isinstance(settings.merge, GatedSettings):
        gates = LearnedGates(size=settings.size)
        return GatedMerge(symbols=symbols, size=settings.size, levels=settings.merge.levels, gates=gates)
    return IdentityMerge(symbols=symbols, size=settings.size)


def build_rules(settings: Sequence[NothingLeftSettings | LimitSettings]) -> list[StopRule]:
    """Build the rules that end training, in the same order."""
    return [_rule(rule) for rule in settings]


def _rule(settings: NothingLeftSettings | LimitSettings) -> StopRule:
    match settings.kind:
        case "nothing left to learn":
            return NothingLeftToLearn()
        case "examples":
            return MaxExamples(limit=int(settings.limit))
        case "compute":
            return MaxCompute(characters=int(settings.limit))
        case "hours":  # pragma: no branch, there is no other kind
            return MaxHours(hours=settings.limit)
