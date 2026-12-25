"""Turns names in the settings into parts. The only place that knows which name belongs to which class."""

from collections.abc import Mapping, Sequence

import torch

from caspr.core.requests import Example
from caspr.core.vocabulary import Vocabulary
from caspr.data.few_words import few_words, split_of
from caspr.data.mix import MixedTasks
from caspr.data.rounds import RoundsByLength
from caspr.data.samplers import AdaptiveSampler, Rounds, Sampler, SizeSampler, TaskExamples, UniformSampler
from caspr.data.segments import InputBuilder, LastSegmentInput, SegmentInput
from caspr.data.word_pairs import KIND_OF, SAME_KIND, TRANSLATION, PairMaker
from caspr.experiments.settings import (
    AdaptiveSettings,
    DataSettings,
    EverythingSettings,
    FixedMixSettings,
    GatedSettings,
    LimitSettings,
    ModelSettings,
    NothingLeftSettings,
)
from caspr.model.caspr import CasprModel
from caspr.model.encoder import TransformerEncoder
from caspr.model.identity import IdentityMerge, Merge
from caspr.model.merge import GatedMerge, LearnedGates
from caspr.model.reader import AttentionReader
from caspr.training.fit import Course
from caspr.training.stopping import MaxCompute, MaxExamples, MaxHours, NothingLeftToLearn, StopRule

RELATIONS = {"translation": TRANSLATION, "same kind": SAME_KIND, "is a": KIND_OF}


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


def build_course(
    settings: EverythingSettings | FixedMixSettings | AdaptiveSettings,
    tasks: Mapping[str, Sequence[Example]],
    *,
    batch_size: int,
    seed: int,
) -> Course:
    """Choose how the tasks are mixed. Positions follow the order of the tasks, and then of their examples."""
    lengths = [example.request.input.length for examples in tasks.values() for example in examples]
    if isinstance(settings, EverythingSettings):
        return RoundsByLength(lengths, batch_size=batch_size, seed=seed)
    counts = [
        TaskExamples(
            name=name, count=len(examples), watched=settings.watched if len(examples) >= settings.watch_from else 0
        )
        for name, examples in tasks.items()
    ]
    rounds = Rounds(seed=seed, steps=settings.steps, batch_size=batch_size)
    return MixedTasks(tasks=counts, lengths=lengths, sampler=_sampler(settings, counts, rounds), rounds=rounds)


def _sampler(settings: FixedMixSettings | AdaptiveSettings, tasks: Sequence[TaskExamples], rounds: Rounds) -> Sampler:
    if isinstance(settings, AdaptiveSettings):
        return AdaptiveSampler(
            tasks=tasks, rounds=rounds, minimum_share=settings.minimum_share, watch_from=settings.watch_from
        )
    return (UniformSampler if settings.kind == "uniform" else SizeSampler)(tasks=tasks, rounds=rounds)


def build_word_pairs(names: Sequence[str], *, build: InputBuilder) -> dict[str, Mapping[str, tuple[Example, ...]]]:
    """Make tasks about two words, per split. The words are made up by hand, until a real source is chosen."""
    maker = PairMaker(build=build, split_of=split_of, others_per_yes=1, seed=0)
    return {name: maker.examples(few_words(), RELATIONS[name]).splits for name in names}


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
