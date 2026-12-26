"""Turns names in the settings into parts. The only place that knows which name belongs to which class."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import torch

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.conceptnet import read_translations
from caspr.data.features import KNOWN, DeclaredFeatures, read_features, shuffle_features
from caspr.data.few_words import few_words, split_of
from caspr.data.items import Dataset
from caspr.data.lexicon import Translate, by_concept, by_word, choose_words, most_common, only
from caspr.data.mix import MixedTasks
from caspr.data.rounds import RoundsByLength
from caspr.data.samplers import AdaptiveSampler, Rounds, Sampler, SizeSampler, TaskExamples, UniformSampler
from caspr.data.segments import LastSegmentInput, SegmentInput
from caspr.data.self_supervised import CHANGES, ChangedOrNot, HiddenCharacter, MissingSpace, SameText, different_texts
from caspr.data.splits import split_by_name
from caspr.data.tasks import AskLabel, Task
from caspr.data.word_pairs import KIND_OF, SAME_KIND, TRANSLATION, Lexicon, PairExamples, PairMaker
from caspr.data.wordnet import read_wordnet
from caspr.experiments.settings import (
    AdaptiveSettings,
    ChangedSettings,
    EverythingSettings,
    FeatureSettings,
    FewWordSettings,
    FileSettings,
    FixedMixSettings,
    HiddenCharacterSettings,
    LabelSettings,
    LimitSettings,
    MissingSpaceSettings,
    ModelSettings,
    NothingLeftSettings,
    RealWordSettings,
    SameTextSettings,
    TaskOnData,
)
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
from caspr.model.encoder import TransformerEncoder
from caspr.model.merge import GatedMerge, LearnedGates
from caspr.model.reader import AttentionReader
from caspr.training.fit import Course
from caspr.training.stopping import MaxCompute, MaxExamples, MaxHours, NothingLeftToLearn, StopRule

RELATIONS = {"translation": TRANSLATION, "same kind": SAME_KIND, "is a": KIND_OF}


def build_task(settings: TaskOnData, data: Dataset) -> Task:
    """Build what turns the items of this data into examples."""
    match settings:
        case LabelSettings():
            return AskLabel(
                task=Token(task=settings.field),
                field=settings.field,
                candidates=data.values(settings.field),
                build=SegmentInput() if settings.segments == "all" else LastSegmentInput(),
            )
        case ChangedSettings():
            name = settings.change.replace(" ", "_")
            return ChangedOrNot(task=Token(task=name), change=CHANGES[settings.change])
        case HiddenCharacterSettings():
            seen = sorted({character for text in different_texts(data.items()) for character in text})
            candidates = tuple(Token(character=character) for character in seen)
            return HiddenCharacter(task=Token(task="hidden_character"), candidates=candidates, share=settings.share)
        case MissingSpaceSettings():
            return MissingSpace(task=Token(task="missing_space"))
        case SameTextSettings():  # pragma: no branch, there is no other kind
            return SameText(task=Token(task="same_text"))


def feature_file(name: str, settings: FileSettings) -> Path:
    """Find a file with features: the one at its path, or else the one with this name that CASPr comes with."""
    return KNOWN / f"{name}.toml" if settings.path is None else Path(settings.path)


def build_features(settings: FeatureSettings, *, seed: int) -> DeclaredFeatures:
    """Read what is known about tokens. Every seed shuffles in another way."""
    paths = {name: feature_file(name, file) for name, file in settings.files.items()}
    known = read_features(*paths.values())  # all at once, which refuses a token that is described twice
    for name, file in settings.files.items():
        if file.shuffled:
            known |= shuffle_features(read_features(paths[name]), seed=seed)
    return known


def build_model(features: FeatureSettings, settings: ModelSettings, vocabulary: Vocabulary, *, seed: int) -> CasprModel:
    """Build a model with random weights."""
    torch.manual_seed(seed)
    size, dropout, encoder, reader = settings.size, settings.dropout, settings.encoder, settings.reader
    return CasprModel(
        merge=GatedMerge(symbols=len(vocabulary), size=features.size, gates=LearnedGates(size=features.size)),
        connector=Connector(features=features.size, model=size),
        encoder=TransformerEncoder(size=size, layers=encoder.layers, heads=encoder.heads, dropout=dropout),
        reader=AttentionReader(size=size, layers=reader.layers, heads=reader.heads, dropout=dropout),
        projector=Projector(model=size, features=features.size, limited=settings.projection == "tanh"),
    )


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
    tasks: Mapping[str, FewWordSettings | RealWordSettings], *, file: Callable[[str], Path]
) -> dict[str, PairExamples]:
    """Make the tasks about two words. `file` gives the path of a source by its name in the manifest."""
    lexicons: dict[RealWordSettings, Lexicon] = {}  # tasks about the same words read the sources once
    made = {}
    for name, settings in tasks.items():
        if isinstance(settings, FewWordSettings):
            lexicon, maker = few_words(), PairMaker(build=SegmentInput(), split_of=split_of, others_per_yes=1, seed=0)
        else:
            words = replace(settings, relation="translation", at_most=0)
            if words not in lexicons:
                lexicons[words] = _real_words(settings, file)
            lexicon = lexicons[words]
            maker = PairMaker(
                build=SegmentInput(), split_of=split_by_name, others_per_yes=1, seed=0, at_most=settings.at_most
            )
        made[name] = maker.examples(lexicon, RELATIONS[settings.relation])
    return made


def _real_words(settings: RealWordSettings, file: Callable[[str], Path]) -> Lexicon:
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


def build_rules(settings: Mapping[str, NothingLeftSettings | LimitSettings]) -> list[StopRule]:
    """Build the rules that end training, in the same order."""
    return [_rule(rule) for rule in settings.values()]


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
