"""Prepares the tasks of a run, and trains one model on them, as the settings say."""

from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import accumulate
from pathlib import Path
from typing import Literal, Protocol

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.data.adapters import Corpus, Length, read_together
from caspr.data.chains import Chain
from caspr.data.entities import NAMED, multinerd
from caspr.data.features import Declare
from caspr.data.helpsteer import COMPARED, helpsteer2, helpsteer3
from caspr.data.inference import TRANSLATED, breaking_nli, xnli
from caspr.data.inflection import GENDERED, INFLECTED, WITHOUT_NOUNS, inflection, noun_genders, treebank_nouns
from caspr.data.manifest import Files, fetch, read_manifest
from caspr.data.massive import LOCALES, massive
from caspr.data.meanings import IN_SENTENCES, NOUNS, noun_kinds, word_senses
from caspr.data.opinions import IRONIC, TOXIC, TWEETS, dbrd, multipico, toxicity, tweets
from caspr.data.programs import program_pairs, program_parts, programs
from caspr.data.reading import ASKED, squad_nl, xquad
from caspr.data.records import Dataset, Language, Record, take
from caspr.data.sick import COLUMNS, sick
from caspr.data.splits import Split
from caspr.data.treebanks import TREEBANKS, treebank
from caspr.evaluation.scores import (
    NEGATIONS,
    Distances,
    MostCommonAnswer,
    WordOverlap,
    accuracy,
    pairs_in_order,
    right_answers,
)
from caspr.experiments.build import (
    RELATIONS,
    build_annotator,
    build_course,
    build_declare,
    build_redaction,
    build_rules,
    build_word_pairs,
)
from caspr.experiments.saved import Start, features_of, start_model
from caspr.experiments.settings import (
    DataSettings,
    EverythingSettings,
    FewWordSettings,
    LabelSettings,
    MetricName,
    OnData,
    OrderSettings,
    RealWordSettings,
    RunSettings,
    SavedFeatureSettings,
    TaskOnData,
)
from caspr.model.predictor import Predictor
from caspr.objective.hinge import RankingHinge
from caspr.training.adapt import place_by_average
from caspr.training.fit import FitSettings, Outcome, Symbols, Training

DATA = Path("data")
METRICS = {"accuracy": right_answers, "pairs in order": pairs_in_order}
LEARNING: Mapping[str, Symbols] = {"no": "all", "known": "new", "all": "none"}  # which symbols, by what is frozen

type InRound = Callable[[int], Callable[[int], Example]]  # from a round to what gives the example at a position
type Look = Callable[[int, Mapping[str, float]], None]
type Read = Callable[[DataSettings, frozenset[str]], Dataset]  # with the labels that are needed


@dataclass(frozen=True, kw_only=True)
class TaskData:
    """The examples of one task per split, with their features, and what belongs to them."""

    splits: Mapping[str, Sequence[Example]]
    metric: Callable[[Sequence[Example], Sequence[Distances]], float]
    report: str
    references: Mapping[str, float]  # scores on the test examples of what needs no neural network
    in_round: InRound | None = None  # for a task that varies: other training examples in every round


@dataclass(frozen=True, kw_only=True)
class Trained:
    """A model with the weights at the end of training, and how training went."""

    start: Start
    parameters: int
    outcome: Outcome

    @property
    def predictor(self) -> Predictor:
        """The model and its vocabulary, which training changed."""
        return self.start.predictor

    def score(self, task: TaskData, split: str) -> float:
        """Score the answers on one split, with the metric of the task."""
        return _score(self.predictor, task, task.splits[split])


def file(name: str) -> Path:
    """Return the path of a source in the manifest, after downloading it if needed."""
    return fetch(read_manifest(DATA / "manifest.toml")[name], DATA / "raw")


def load(settings: DataSettings, needs: frozenset[str]) -> Dataset:
    """Read the records from the source that is asked for. Refuses before reading if a label is not there."""
    if settings.source not in CORPORA:
        msg = f"there is no source '{settings.source}', only {', '.join(CORPORA)}"
        raise ValueError(msg)
    known = CORPORA[settings.source]
    if settings.language == "all":
        corpora = [_open(known, language, longest=settings.longest) for language in known.languages]
        return read_together(corpora, settings.split, needs=needs)
    if settings.language not in known.languages:
        msg = f"'{settings.source}' is in {', '.join(known.languages)}, not in {settings.language}"
        raise ValueError(msg)
    return _open(known, settings.language, longest=settings.longest).read(settings.split, needs=needs)


def _open(known: Known, language: Language, *, longest: int | None) -> Corpus:
    corpus = known.open(language)
    return corpus if longest is None else replace(corpus, filters=(*corpus.filters, Length(at_most=longest)))


@dataclass(frozen=True, kw_only=True)
class Known:
    """A dataset that can be named in the settings, and the languages that it has."""

    languages: tuple[Language, ...]
    open: Callable[[Language], Corpus]


class OpenIn(Protocol):
    """Describes a dataset in one language. `file` gives the path of a source in the manifest."""

    def __call__(self, file: Files, /, *, language: Language) -> Corpus:
        """Read nothing yet."""


def _known(languages: Iterable[Language], corpus: OpenIn) -> Known:
    return Known(languages=tuple(languages), open=lambda language: corpus(file, language=language))


def _parts(file: Files, name: str) -> list[Path]:
    return [file(f"{name}_{part}") for part in ("train", "validation")]


# A new dataset is one more entry here
CORPORA: Mapping[str, Known] = {
    "breaking_nli": _known(("en",), breaking_nli),
    "dbrd": _known(("nl",), dbrd),
    "helpsteer2": _known(
        ("en",), lambda file, language: helpsteer2(lambda: _parts(file, "helpsteer2"), language=language)
    ),
    "helpsteer3": _known(
        COMPARED, lambda file, language: helpsteer3(lambda: _parts(file, "helpsteer3"), language=language)
    ),
    "massive": _known(LOCALES, lambda file, language: massive(lambda: file("massive"), language=language)),
    "multinerd": _known(NAMED, multinerd),
    "multipico": _known(IRONIC, multipico),
    # Programs are not in a natural language. Most of their comments are in English
    "program_pairs": _known(("en",), program_pairs),
    "program_parts": _known(("en",), program_parts),
    "noun_genders": _known(GENDERED, noun_genders),
    "programs": _known(("en",), programs),
    "sick": _known(COLUMNS, lambda file, language: sick(lambda: file("sick"), language=language)),
    "squad_nl": _known(("nl",), squad_nl),
    "textdetox": _known(TOXIC, toxicity),
    "treebank_nouns": _known(WITHOUT_NOUNS, treebank_nouns),
    "treebanks": _known(TREEBANKS, treebank),
    "tweets": _known(TWEETS, tweets),
    "unimorph": _known(INFLECTED, inflection),
    "wordnet": _known(NOUNS, noun_kinds),
    "xl_wsd": _known(IN_SENTENCES, word_senses),
    "xnli": _known(TRANSLATED, xnli),
    "xquad": _known(ASKED, xquad),
}


def prepare(settings: RunSettings, *, read: Read = load) -> dict[str, TaskData]:
    """Read the data, make the examples of every task, and declare what is known."""
    declare = build_declare(features_of(settings.features), seed=settings.seed, file=file)
    named, described = settings.tasks.named, settings.tasks.data
    word_pairs = build_word_pairs(
        {name: task for name, task in named.items() if isinstance(task, FewWordSettings | RealWordSettings)}, file=file
    )
    needs: dict[str, frozenset[str]] = {}
    for task in named.values():
        if isinstance(task, OnData):
            taken_out = {task.redact.concept} if isinstance(task, LabelSettings) and task.redact else set[str]()
            needs[task.data] = needs.get(task.data, frozenset()) | build_annotator(task).needs | taken_out
    # Every source is read once, whatever the number of tasks
    data = {name: read(described[name], own) for name, own in needs.items()}
    tasks = {}
    for name, task in named.items():
        if isinstance(task, FewWordSettings | RealWordSettings):
            # What gives the answer away is not declared
            hidden = replace(declare, hidden_roles=RELATIONS[task.relation].given_away_by)
            made = word_pairs[name]
            tasks[name] = _task_data(made.splits, task.metric, made.report(), hidden)
        else:
            hidden = replace(declare, hidden_keys=frozenset(task.hidden_keys))
            tasks[name] = _on_data(
                name, task, data[task.data], described=described[task.data], declare=hidden, seed=settings.seed
            )
    return tasks


def _on_data(  # noqa: PLR0913, only called by the function above
    name: str, task: TaskOnData, data: Dataset, *, described: DataSettings, declare: Declare, seed: int
) -> TaskData:
    """Make the examples of one task. Which records it may train on follows from the data and the seed only."""
    plan = described.split
    annotator = build_annotator(task)
    # A task about the text itself takes the texts of a record apart. Only their order needs them together
    alone = annotator.prepare is not None and not isinstance(task, OrderSettings)
    chain = Chain(name=name, data=data, annotator=annotator, alone=alone)
    used: dict[Split, Sequence[Record]] = {}
    for split, count in task.records().items():
        records = chain.records(split)
        if count != "all" and count > len(records):
            msg = f"the task '{name}' asks for {count} records in {split}, and there are only {len(records)}"
            raise ValueError(msg)
        # Every seed of a run trains on other records. What is scored is the same for all of them
        part = seed if split == "train" else 0
        used[split] = records if count == "all" else take(records, count, plan=plan, part=part)
    seeds = {split: f"{seed if split == 'train' else plan.seed}, {name}, {split}" for split in used}
    training = chain
    if isinstance(task, LabelSettings) and task.redact is not None and used["train"]:  # and never what is scored
        training = replace(chain, annotator=build_redaction(task.redact, annotator, used["train"]))
    splits: dict[str, list[Example]] = {
        split: (training if split == "train" else chain).examples(records, seed=seeds[split])
        for split, records in used.items()
    }
    for split in ("train", "test"):
        if not splits[split] and task.records()[split]:
            msg = f"the task '{name}' has no examples in {split}"
            raise ValueError(msg)
    made = _task_data(splits, task.metric, data.report(), declare)
    renewed = training.renewed(used["train"], seed=seeds["train"])
    if renewed is not None:
        made = replace(made, in_round=lambda number: _declared(renewed.in_round(number), declare))
    if isinstance(task, LabelSettings) and "word overlap" in task.references and used["train"]:
        known, test = ([_two_texts(record) for record in used[split]] for split in ("train", "test"))
        overlap = WordOverlap.learn(known, _answers(splits["train"]), negations=_negations(described.language))
        score = accuracy(overlap.answer(test), _answers(splits["test"]))
        made = replace(made, references={**made.references, "word overlap": score})
    return made


def _negations(language: Language | Literal["all"]) -> frozenset[str]:
    return frozenset().union(*NEGATIONS.values()) if language == "all" else NEGATIONS[language]


def _task_data(splits: Mapping[str, Sequence[Example]], metric: MetricName, report: str, declare: Declare) -> TaskData:
    """Declare what is known, and score always giving the most common answer. Ranks have no such answer."""
    counts = ", ".join(f"{split} {len(examples)}" for split, examples in splits.items())
    known, test = _answers(splits.get("train", ())), _answers(splits.get("test", ()))
    references = (
        {"most common answer": accuracy([MostCommonAnswer.learn(known).token] * len(test), test)}
        if known and test
        else {}
    )
    if declare.words is not None:
        inputs = (example.input for examples in splits.values() for example in examples)
        report = f"{declare.words.report(inputs)}\n{report}"
    return TaskData(
        splits={split: [declare.example(example) for example in examples] for split, examples in splits.items()},
        metric=METRICS[metric],
        report=f"examples: {counts}\n{report}",
        references=references,
    )


def _answers(examples: Sequence[Example]) -> list[Token]:
    return [answer for example in examples for answer in example.answers()]


def _two_texts(record: Record) -> tuple[str, str]:
    first, second = record.segments
    return first.text, second.text


def _declared(example: Callable[[int], Example], declare: Declare) -> Callable[[int], Example]:
    return cache(lambda position: declare.example(example(position)))  # asked for more than once in a step


def _joined(tasks: Mapping[str, TaskData]) -> InRound | None:
    """Put the examples of all tasks in one list, those that vary and those that don't."""
    if all(task.in_round is None for task in tasks.values()):
        return None
    lists = [(task.splits.get("train", ()), task.in_round) for task in tasks.values()]
    starts = list(accumulate((len(own) for own, _ in lists), initial=0))

    def in_round(number: int) -> Callable[[int], Example]:
        ways = [own.__getitem__ if renewed is None else renewed(number) for own, renewed in lists]

        def example(position: int) -> Example:
            task = bisect_right(starts, position) - 1
            return ways[task](position - starts[task])

        return example

    return in_round


def train(
    tasks: Mapping[str, TaskData], settings: RunSettings, *, look: Look, checkpoint: Path | None = None
) -> Trained:
    """Train on the training examples of all tasks. Never touches the test examples.

    `look` gets the number of the round, and per task the scores on the first 1,000 training examples and on
    development.
    """
    training, features = settings.training, settings.features
    # A task can be there only to be tested
    examples = {name: own for name, task in tasks.items() if (own := task.splits.get("train", ()))}
    if training.rounds and not examples:
        msg = "no task has examples to train on, so the number of rounds has to be 0"
        raise ValueError(msg)
    sampler = settings.tasks.sampler if examples else EverythingSettings(kind="everything")  # without tasks: nothing
    start = start_model(settings)
    predictor = start.predictor
    known = len(predictor.vocabulary)
    if isinstance(features, SavedFeatureSettings) and features.new_answers == "averaged":
        place_by_average(predictor, [example for own in examples.values() for example in own])

    def on_round(number: int) -> None:
        if number % training.metrics.every == 0:
            scores: dict[str, float] = {}
            for name, task in tasks.items():
                seen = {"training": examples.get(name, ())[:1000], "development": task.splits.get("dev", ())}
                scores |= {f"{name}/{kind}": _score(predictor, task, some) for kind, some in seen.items() if some}
            look(number, scores)

    outcome = Training(
        model=predictor.model,
        examples=[example for own in examples.values() for example in own],
        in_round=_joined(tasks),
        vocabulary=predictor.vocabulary,
        objective=RankingHinge(epsilon=training.epsilon),
        course=build_course(sampler, examples, batch_size=training.batch_size, seed=settings.seed),
        rules=build_rules(training.stop),
        settings=FitSettings(
            rounds=training.rounds,
            seed=settings.seed,
            learning_rate=training.learning_rate,
            weight_decay=training.weight_decay,
            symbols=LEARNING[features.frozen] if isinstance(features, SavedFeatureSettings) else "all",
        ),
        known=known,
    ).run(on_round=on_round, checkpoint=checkpoint, save_every=training.checkpoints.every)
    parameters = sum(parameter.numel() for parameter in predictor.model.parameters())
    return Trained(start=start, parameters=parameters, outcome=outcome)


def _score(predictor: Predictor, task: TaskData, examples: Sequence[Example]) -> float:
    asked = [example.requests() for example in examples]
    given = iter(predictor.predict_all([request for own in asked for request in own]))
    return task.metric(examples, [[next(given).distances for _ in own] for own in asked])
