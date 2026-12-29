"""Turns names in the settings into parts. The only place that knows which name belongs to which class."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import product
from pathlib import Path

import torch

from caspr.core.requests import Example, Rank
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.data.conceptnet import read_translations
from caspr.data.features import KNOWN, Declare, DeclaredFeatures, read_features, shuffle_features
from caspr.data.few_words import few_words, split_of
from caspr.data.lexicon import Translate, by_concept, by_word, choose_words, most_common, only
from caspr.data.manifest import Files
from caspr.data.mix import MixedTasks
from caspr.data.placeholders import Generic, Put, Removed, Replaced, Substitute, Typed, Words, stretches
from caspr.data.prepare import CHANGES, ChangeText, HideCharacters, HideWord, RemoveSpaces, ShuffleSegments
from caspr.data.records import Choice, Record, Text
from caspr.data.rounds import RoundsByLength
from caspr.data.samplers import (
    AdaptiveSampler,
    GivenSampler,
    Rounds,
    Sampler,
    SizeSampler,
    TaskExamples,
    UniformSampler,
)
from caspr.data.segments import LastSegmentInput, SegmentInput
from caspr.data.splits import split_by_name
from caspr.data.tasks import Annotator, Prepare, Task
from caspr.data.word_pairs import KIND_OF, SAME_KIND, TRANSLATION, Lexicon, PairExamples, PairMaker
from caspr.data.wordnet import read_wordnet
from caspr.data.words import WordSpans, bare_spans, concept_features, read_words, word_features
from caspr.experiments.settings import (
    AdaptiveSettings,
    AddedSettings,
    AllAtOnceSettings,
    AttentionSettings,
    ChangedSettings,
    EverythingSettings,
    FeatureSettings,
    FewWordSettings,
    FileSettings,
    GatedSettings,
    GivenSettings,
    HiddenCharacterSettings,
    HiddenWordSettings,
    InRoundsSettings,
    LabelSettings,
    LimitSettings,
    MissingSpaceSettings,
    Mix,
    MixedSettings,
    ModelSettings,
    NothingLeftSettings,
    OneAtATimeSettings,
    OneProducer,
    OrderSettings,
    RankSettings,
    RealWordSettings,
    RedactSettings,
    SizeSettings,
    TaskOnData,
    TextSettings,
    UngroupedSettings,
    UniformSettings,
)
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
from caspr.model.encoder import TransformerEncoder
from caspr.model.identity import Merge
from caspr.model.merge import AddedMerge, ClosingGates, GatedMerge, LearnedGates, UngroupedMerge
from caspr.model.producer import AllAtOnce, InRounds, OneAtATime, Producer
from caspr.model.reader import AttentionReader, MixedReader, Reader
from caspr.training.fit import Course
from caspr.training.stopping import MaxCompute, MaxExamples, MaxHours, NothingLeftToLearn, StopRule

RELATIONS = {"translation": TRANSLATION, "same kind": SAME_KIND, "is a": KIND_OF}


def build_annotator(settings: TaskOnData) -> Annotator:
    """Build what turns records into examples. The self-supervised ones make their own labels."""
    known = settings.known
    match settings:
        case LabelSettings():
            task = Task(
                concept=settings.concept,
                answer=Choice,
                asked_of=settings.asked_of,
                candidates=settings.candidates,
                space=settings.space,
                otherwise=settings.otherwise,
                given_away_by=frozenset(settings.given_away_by),
            )
            build = SegmentInput() if settings.segments == "all" else LastSegmentInput()
            return Annotator(tasks=(task,), known=known, build=build)
        case RankSettings():
            task = Task(
                concept=settings.concept,
                answer=Rank,
                asked_of="segment",
                candidates=(settings.low, settings.high),
                given_away_by=frozenset(settings.given_away_by),
            )
            return Annotator(tasks=(task,), known=known)
        case TextSettings():
            wanted = (frozenset(map(Token, (*settings.expects, *one))) for one in product(*settings.combine))
            tasks = tuple(Task(concept=settings.concept, answer=Text, expects=expects) for expects in wanted)
            return Annotator(tasks=tasks, known=known, producer=build_producer(settings.producer))
        case _:
            task, prepare = _self_supervised(settings)
            return Annotator(tasks=(task,), known=known, prepare=prepare)


def build_redaction(settings: RedactSettings, annotator: Annotator, records: Sequence[Record]) -> Annotator:
    """Build the same annotator, for training only: it takes words out first. The records give words and lengths."""
    words = Words.labeled(records, settings.concept)
    put: Put
    match settings.kind:
        case "typed":
            put = Typed(words=words, hidden=frozenset(key for task in annotator.tasks for key in task.given_away))
        case "generic":
            put = Generic(words=words)
        case "removed":
            put = Removed()
        case "replaced":  # pragma: no branch, there is no other kind
            put = Replaced(words=words)
    return replace(annotator, prepare=Substitute(find=stretches(settings.concept), put=put, share=settings.share))


def build_producer(settings: OneProducer) -> Producer:
    """Build what asks for the characters of a new text."""
    match settings:
        case OneAtATimeSettings():
            return OneAtATime()
        case AllAtOnceSettings():
            return AllAtOnce(spare=settings.spare)
        case InRoundsSettings():  # pragma: no branch, there is no other kind
            return InRounds(spare=settings.spare)


def _self_supervised(
    settings: ChangedSettings | HiddenCharacterSettings | HiddenWordSettings | MissingSpaceSettings | OrderSettings,
) -> tuple[Task, Prepare]:
    """Build a task together with the step that makes its labels."""
    yes_or_no = ("yes", "no")
    match settings:
        case ChangedSettings():
            name = settings.change.replace(" ", "_")
            task = Task(concept=name, answer=Choice, candidates=yes_or_no, space="answer")
            return task, ChangeText(concept=name, change=CHANGES[settings.change])
        case HiddenCharacterSettings():
            task = Task(concept="hidden_character", answer=Text, asked_of="stretch")
            return task, HideCharacters(concept=task.concept, share=settings.share)
        case HiddenWordSettings():
            task = Task(concept="hidden_word", answer=Text, asked_of="stretch")
            return task, HideWord(concept=task.concept)
        case MissingSpaceSettings():
            name = "missing_space"
            task = Task(concept=name, answer=Choice, asked_of="stretch", candidates=yes_or_no, space="answer")
            return task, RemoveSpaces(concept=name)
        case OrderSettings():  # pragma: no branch, there is no other kind
            task = Task(concept="order", answer=Rank, asked_of="segment", candidates=("start", "end"))
            return task, ShuffleSegments(concept=task.concept)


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


def build_declare(settings: FeatureSettings, *, seed: int, file: Files) -> Declare:
    """Build what declares features on examples. `file` gives the path of a source, if words get their meaning."""
    known = build_features(settings, seed=seed)
    if settings.words == "no":
        return Declare(source=known, levels=settings.levels)
    if settings.words == "bare":
        return Declare(source=known, levels=settings.levels, words=bare_spans())
    meanings, wordnet = read_words(file)
    words = word_features(meanings)
    known |= concept_features(words, wordnet)
    if settings.words == "shuffled":
        words = shuffle_features(words, seed=seed)
    return Declare(source=known, levels=settings.levels, words=WordSpans(known=words, meanings=meanings))


def _merge(settings: FeatureSettings, *, symbols: int) -> Merge:
    size = settings.size
    match settings.merge:
        case GatedSettings():
            return GatedMerge(symbols=symbols, size=size, gates=LearnedGates(size=size))
        case UngroupedSettings():
            return UngroupedMerge(symbols=symbols, size=size, gates=LearnedGates(size=size))
        case AddedSettings():  # pragma: no branch, there is no other kind
            return AddedMerge(symbols=symbols, size=size, gates=ClosingGates(size=size))


def _reader(settings: ModelSettings) -> Reader:
    size, reader = settings.size, settings.reader
    attention = AttentionReader(
        size=size, layers=reader.layers, heads=reader.heads, dropout=settings.dropout, segments=settings.segments
    )
    match reader:
        case AttentionSettings():
            return attention
        case MixedSettings():  # pragma: no branch, there is no other kind
            return MixedReader(size=size, read=attention)


def build_model(features: FeatureSettings, settings: ModelSettings, vocabulary: Vocabulary, *, seed: int) -> CasprModel:
    """Build a model with random weights."""
    torch.manual_seed(seed)
    size, encoder = settings.size, settings.encoder
    dropout, segments = settings.dropout, settings.segments
    return CasprModel(
        merge=_merge(features, symbols=len(vocabulary)),
        connector=Connector(features=features.size, model=size),
        encoder=TransformerEncoder(
            size=size, layers=encoder.layers, heads=encoder.heads, dropout=dropout, segments=segments
        ),
        reader=_reader(settings),
        projector=Projector(model=size, features=features.size, limited=settings.projection == "tanh"),
    )


def build_course(
    settings: EverythingSettings | Mix,
    tasks: Mapping[str, Sequence[Example]],
    *,
    batch_size: int,
    seed: int,
) -> Course:
    """Choose how the tasks are mixed, and which are large enough to watch.

    Positions follow the order of the tasks, and then of their examples.
    """
    lengths = [example.input.length for examples in tasks.values() for example in examples]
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


def _sampler(settings: Mix, tasks: Sequence[TaskExamples], rounds: Rounds) -> Sampler:
    match settings:
        case UniformSettings():
            return UniformSampler(tasks=tasks, rounds=rounds)
        case SizeSettings():
            return SizeSampler(tasks=tasks, rounds=rounds, exponent=settings.exponent)
        case GivenSettings():
            return GivenSampler(tasks=tasks, rounds=rounds, weights=settings.weights)
        case AdaptiveSettings():  # pragma: no branch, there is no other kind
            return AdaptiveSampler(tasks=tasks, rounds=rounds, minimum_share=settings.minimum_share)


def build_word_pairs(
    tasks: Mapping[str, FewWordSettings | RealWordSettings], *, file: Files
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


def _real_words(settings: RealWordSettings, file: Files) -> Lexicon:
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
