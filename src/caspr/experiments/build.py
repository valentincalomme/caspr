"""Turns names in the settings into parts. The only place that knows which name belongs to which class."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from caspr.core.requests import Example
from caspr.core.vocabulary import Vocabulary
from caspr.data.conceptnet import read_translations
from caspr.data.features import DeclaredFeatures, default_features, shuffle_features
from caspr.data.few_words import few_words, split_of
from caspr.data.lexicon import Translate, by_concept, by_word, choose_words, most_common, only
from caspr.data.mix import MixedTasks
from caspr.data.rounds import RoundsByLength
from caspr.data.samplers import AdaptiveSampler, Rounds, Sampler, SizeSampler, TaskExamples, UniformSampler
from caspr.data.segments import InputBuilder, LastSegmentInput, SegmentInput
from caspr.data.splits import split_by_name
from caspr.data.word_pairs import KIND_OF, SAME_KIND, TRANSLATION, Lexicon, PairExamples, PairMaker
from caspr.data.wordnet import read_wordnet
from caspr.experiments.settings import (
    AdaptiveSettings,
    DataSettings,
    EverythingSettings,
    FeatureSettings,
    FewWordPairs,
    FixedMixSettings,
    GatedSettings,
    LimitSettings,
    ModelSettings,
    NothingLeftSettings,
    NoWordPairs,
    RealWordPairs,
)
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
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


def build_features(settings: FeatureSettings, *, seed: int) -> DeclaredFeatures | None:
    """Choose what is known about tokens. Every seed shuffles in another way."""
    match settings.kind:
        case "none":
            return None
        case "default":
            return default_features()
        case "shuffled":  # pragma: no branch, there is no other kind
            return shuffle_features(default_features(), seed=seed)


def build_model(settings: ModelSettings, vocabulary: Vocabulary, *, seed: int) -> CasprModel:
    """Build a model with random weights."""
    torch.manual_seed(seed)
    size, heads, dropout = settings.size, settings.heads, settings.dropout
    return CasprModel(
        merge=_merge(settings, symbols=len(vocabulary)),
        connector=Connector(features=size, model=size),
        encoder=TransformerEncoder(size=size, layers=settings.layers, heads=heads, dropout=dropout),
        reader=AttentionReader(
            size=size,
            layers=settings.reader_layers,
            heads=heads,
            dropout=dropout,
        ),
        projector=Projector(model=size, features=size, limited=settings.projection == "tanh"),
    )


def _merge(settings: ModelSettings, *, symbols: int) -> Merge:
    if isinstance(settings.merge, GatedSettings):
        gates = LearnedGates(size=settings.size)
        return GatedMerge(symbols=symbols, size=settings.size, gates=gates)
    return IdentityMerge(symbols=symbols, size=settings.size)


def build_course(
    settings: EverythingSettings | FixedMixSettings | AdaptiveSettings,
    tasks: Mapping[str, Sequence[Example]],
    *,
    batch_size: int,
    seed: int,
) -> Course:
    """Choose how the tasks are mixed, and which are large enough to watch.

    Positions follow the order of the tasks, and then of their examples.
    """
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
        return AdaptiveSampler(tasks=tasks, rounds=rounds, minimum_share=settings.minimum_share)
    return (UniformSampler if settings.kind == "uniform" else SizeSampler)(tasks=tasks, rounds=rounds)


def build_word_pairs(
    settings: NoWordPairs | FewWordPairs | RealWordPairs, *, build: InputBuilder, file: Callable[[str], Path]
) -> dict[str, PairExamples]:
    """Make the tasks about two words. `file` gives the path of a source by its name in the manifest."""
    if isinstance(settings, NoWordPairs):
        return {}
    if isinstance(settings, FewWordPairs):
        lexicon, maker = few_words(), PairMaker(build=build, split_of=split_of, others_per_yes=1, seed=0)
    else:
        lexicon = _real_words(settings, file)
        maker = PairMaker(build=build, split_of=split_by_name, others_per_yes=1, seed=0, at_most=settings.at_most)
    return {name: maker.examples(lexicon, RELATIONS[name]) for name in settings.tasks}


def _real_words(settings: RealWordPairs, file: Callable[[str], Path]) -> Lexicon:
    sources: dict[str, Callable[[], Translate]] = {
        "conceptnet": lambda: by_word(read_translations(file("conceptnet"), source="en", target="nl")),
        "wordnet": lambda: by_concept(read_wordnet(file("wordnet-nl")).words()),
    }
    return choose_words(
        read_wordnet(file("wordnet-en")),
        count=settings.nouns,
        choose=most_common if settings.meaning == "most common" else only,
        translate=[sources[name]() for name in settings.dutch_from],
    )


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
