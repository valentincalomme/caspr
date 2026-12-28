"""Tests of preparing tasks, training on them and measuring speed, on a few made-up pairs."""

import itertools
import json
import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
import torch
from pydantic import TypeAdapter

from caspr.core.requests import Rank
from caspr.core.tokens import Token
from caspr.data.helpsteer import CRITERIA
from caspr.data.manifest import SourceFile
from caspr.data.prepare import CHANGES
from caspr.data.records import At, Choice, Dataset, Label, Segment, Text
from caspr.data.segments import SPAN
from caspr.data.splits import Split
from caspr.data.wordnet import Wordnet
from caspr.data.words import Meanings
from caspr.experiments import build, speed
from caspr.experiments import train as module
from caspr.experiments.settings import (
    AdaptiveSettings,
    DataSettings,
    FeatureSettings,
    FewWordSettings,
    FileSettings,
    GivenSettings,
    LabelSettings,
    LimitSettings,
    Mix,
    ModelSettings,
    OneTask,
    RedactSettings,
    RunSettings,
    SizeSettings,
    UniformSettings,
    Words,
)
from caspr.experiments.train import TaskData, Trained, prepare, train

TRANSLATION = FewWordSettings(kind="few words", metric="accuracy", relation="translation")
IS_A = FewWordSettings(kind="few words", metric="accuracy", relation="is a")


def quiet(*_: object) -> None:
    """Look at nothing."""


def run(dataset: Dataset, settings: RunSettings) -> tuple[Trained, dict[str, TaskData]]:
    """Prepare and train."""
    tasks = prepare(settings, read=lambda *_: dataset)
    return train(tasks, settings, look=quiet), tasks


def test_a_run_learns_and_reports_along_the_way(dataset: Dataset, tiny: RunSettings, tiny_model: ModelSettings) -> None:
    """The three splits are the same here, so what is learned by heart is also right on the test."""
    looks: list[tuple[int, Mapping[str, float]]] = []
    settings = replace(
        tiny,
        model=replace(tiny_model, size=64, encoder=replace(tiny_model.encoder, layers=2)),
        training=replace(tiny.training, rounds=150, metrics=replace(tiny.training.metrics, every=20)),
    )
    tasks = prepare(settings, read=lambda *_: dataset)
    trained = train(tasks, settings, look=lambda *look: looks.append(look))
    assert trained.outcome.reason == "nothing left to learn"
    assert trained.score(tasks["entailment"], "test") == 100
    assert looks[0][0] == 20
    assert looks[0][1]["entailment/training"] == looks[0][1]["entailment/development"]


def test_the_control_can_not_see_the_premise(dataset: Dataset, tiny: RunSettings) -> None:
    """Pairs with the same second sentence get the same answer."""
    task = tiny.tasks.named["entailment"]
    assert isinstance(task, LabelSettings)
    named = {"entailment": replace(task, segments="last")}
    trained, tasks = run(dataset, replace(tiny, tasks=replace(tiny.tasks, named=named)))
    same = [
        example
        for record, example in zip(dataset.splits["test"], tasks["entailment"].splits["test"], strict=True)
        if record.segments[1].text == "no dog runs"
    ]
    assert same[0].answers() != same[1].answers()
    one, other = (trained.predictor.predict(example.requests()[0]).answer for example in same)
    assert one == other


def test_a_run_never_uses_the_test_pairs(dataset: Dataset, tiny: RunSettings) -> None:
    """Training goes just as well without them."""
    task = prepare(tiny, read=lambda *_: dataset)["entailment"]
    without = {name: examples for name, examples in task.splits.items() if name != "test"}
    assert train({"entailment": replace(task, splits=without)}, tiny, look=quiet).outcome.reason == "rounds"


@pytest.mark.parametrize("kind", ["examples", "compute", "hours"])
def test_every_limit_can_be_set(
    kind: Literal["examples", "compute", "hours"], dataset: Dataset, tiny: RunSettings
) -> None:
    """A limit of almost nothing ends training after the first step, for that reason."""
    rules = {"limit": LimitSettings(kind=kind, limit=1e-9)}
    outcome = run(dataset, replace(tiny, training=replace(tiny.training, stop=rules)))[0].outcome
    assert (outcome.reason, outcome.progress.steps) == (kind, 1)


@pytest.mark.spec("CONFIG-9")
def test_features_have_a_size_of_their_own(
    dataset: Dataset, tiny: RunSettings, tiny_features: FeatureSettings, tiny_model: ModelSettings
) -> None:
    """A small model on large features, and the other way around."""
    for features, model in ((48, 16), (16, 48)):
        settings = replace(tiny, features=replace(tiny_features, size=features), model=replace(tiny_model, size=model))
        trained, tasks = run(dataset, settings)
        candidate = tasks["entailment"].splits["test"][0].targets[0].candidates[0]
        assert trained.predictor.embedder(candidate).shape == (features,)


def with_words(settings: RunSettings) -> RunSettings:
    """The same run with two tasks about words next to it."""
    named = {**settings.tasks.named, "translation": TRANSLATION, "is a": IS_A}
    return replace(settings, tasks=replace(settings.tasks, named=named))


def with_features(tiny: RunSettings, *, shuffled: bool = False, levels: int = 1) -> RunSettings:
    """The same model every time, with something declared."""
    files = {name: FileSettings(shuffled=shuffled) for name in ("characters", "languages")}
    return with_words(replace(tiny, features=replace(tiny.features, files=files, levels=levels)))


def letters(tasks: Mapping[str, TaskData]) -> dict[str, set[str]]:
    """What the model is told about every letter of the test pairs."""
    placed = [token for example in tasks["entailment"].splits["test"] for token in example.input.tokens]
    return {str(one.token): {str(feature.token) for feature, _ in one.token.features} for one in placed}


@pytest.mark.spec("CONFIG-10")
def test_a_run_gets_the_features_it_asks_for(dataset: Dataset, tiny: RunSettings) -> None:
    """In training as well as in the test, and also for the pairs of words."""
    (few, none), (more, default), (_, shuffled) = (
        run(dataset, settings)
        for settings in (with_words(tiny), with_features(tiny), with_features(tiny, shuffled=True))
    )
    assert not any(letters(none).values())
    assert {"letter:a", "sound:vowel"} <= letters(default)["character:a"]
    assert letters(shuffled)["character:a"] not in ({}, letters(default)["character:a"])
    assert default["is a"].splits["test"][0].input.tokens[0].token.features
    assert more.parameters > few.parameters


@pytest.mark.spec("CONFIG-23", "CONFIG-24", "WORDS-8")
@pytest.mark.parametrize(
    ("words", "dog", "report"),
    [
        ("no", None, "examples"),
        ("bare", SPAN, "words: "),
        ("certain", SPAN.feature("means", Token(concept="1").is_a(concept="3")), "one meaning "),
        ("shuffled", SPAN.feature("means", Token(concept="2")), "one meaning "),
    ],
)
def test_a_run_says_what_words_mean(  # noqa: PLR0913, PLR0917, one fixture each
    words: Words,
    dog: Token | None,
    report: str,
    dataset: Dataset,
    tiny: RunSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only if the task is told the language, and unless it says that this gives the answer away."""
    concepts = {"dog": frozenset({"1"}), "runs": frozenset({"2"})}
    meanings = {"english": Meanings(concepts=concepts, base_forms=frozenset(concepts))}
    wordnet = Wordnet(nouns={}, broader={"1": ("3",)})
    monkeypatch.setattr(build, "read_words", lambda _: (meanings, wordnet))
    task = tiny.tasks.named["entailment"]
    assert isinstance(task, LabelSettings)
    named: dict[str, OneTask] = {"not told": task, "told": replace(task, known=("language",))}
    named["hidden"] = replace(task, known=("language",), hidden_keys=("concept",))
    settings = replace(
        tiny, features=replace(tiny.features, levels=2, words=words), tasks=replace(tiny.tasks, named=named)
    )
    tasks = prepare(settings, read=lambda *_: dataset)
    texts = {segment.text for record in dataset.records() for segment in record.segments}
    assert any("dog" in text for text in texts)
    found = {
        name: {placed.token for one in data.splits["test"] for placed in one.input.tokens}
        for name, data in tasks.items()
    }
    assert dog is None or dog in found["told"]
    assert {SPAN in tokens for tokens in found.values()} == {words != "no"}
    assert not any(token.features for name in ("not told", "hidden") for token in found[name] if token == SPAN)
    assert report in tasks["told"].report


def test_a_letter_that_is_new_in_the_test_can_be_read(dataset: Dataset, tiny: RunSettings) -> None:
    """What is known about it helps, although it never occurred in training."""
    new = Segment(name="hypothesis", text="\u00e9\u00e9n hond")
    test = tuple(replace(record, segments=(record.segments[0], new)) for record in dataset.splits["test"])
    changed = replace(dataset, splits={**dataset.splits, "test": test})
    trained, tasks = run(changed, with_features(tiny, levels=2))
    assert 0 <= trained.score(tasks["entailment"], "test") <= 100


@pytest.mark.parametrize(
    "sampler",
    [
        None,
        UniformSettings(kind="uniform", steps=3, watched=8, watch_from=50),
        SizeSettings(kind="by size", steps=3, watched=8, watch_from=50, exponent=0.5),
        GivenSettings(
            kind="given",
            steps=3,
            watched=8,
            watch_from=50,
            weights={"entailment": 2, "translation": 1, "is a": 1},
        ),
        AdaptiveSettings(kind="adaptive", steps=3, watched=8, watch_from=50, minimum_share=0.33),
    ],
)
def test_word_pairs_are_trained_and_scored_next_to_sick(
    sampler: Mix | None, dataset: Dataset, tiny: RunSettings
) -> None:
    """With every way to mix them. Each task gets a score of its own."""
    settings = with_words(tiny)
    settings = replace(settings, tasks=replace(settings.tasks, sampler=sampler or tiny.tasks.sampler))
    trained, tasks = run(dataset, settings)
    assert list(tasks) == ["entailment", "translation", "is a"]
    assert all(0 <= trained.score(task, "test") <= 100 for task in tasks.values())
    assert sampler is None or trained.outcome.progress.steps == 2 * 3


def test_a_task_without_development_examples_is_measured_on_training_only(tiny: RunSettings, dataset: Dataset) -> None:
    """A list of words can be too short for every split."""
    task = prepare(tiny, read=lambda *_: dataset)["entailment"]
    looks: list[Mapping[str, float]] = []
    short = replace(task, splits={"train": task.splits["train"]})
    train({"entailment": short}, tiny, look=lambda _, scores: looks.append(scores))
    assert [set(scores) for scores in looks] == [{"entailment/training"}] * 2


def test_the_references_are_scored(dataset: Dataset, tiny: RunSettings) -> None:
    """Four of the ten made-up pairs are entailment."""
    references = prepare(tiny, read=lambda *_: dataset)["entailment"].references
    assert references["most common answer"] == 40
    assert set(references) == {"most common answer", "word overlap"}


@pytest.mark.spec("CONFIG-21")
def test_sick_is_loaded_from_the_manifest(monkeypatch: pytest.MonkeyPatch, tiny: RunSettings, tmp_path: Path) -> None:
    """The file named in the manifest is the one that is read, in the language asked for."""
    asked: list[str] = []
    path = tmp_path / "sick.txt"
    columns = ("pair_ID", "sentence_A", "sentence_B", "entailment_label", "sentence_A_original", "sentence_B_original")
    row = ("1", "Een hond rent", "Een dier rent", "ENTAILMENT", "A dog runs", "An animal runs")
    path.write_text("\n".join("\t".join(line) for line in (columns, row)), encoding="utf-8")

    def fetch(source: SourceFile, _: Path) -> Path:
        asked.append(source.address.rpartition("/")[2])
        return path

    monkeypatch.setattr(module, "fetch", fetch)
    module.file("conceptnet")
    described = replace(tiny.tasks.data["pairs"], source="sick", language="nl")
    [record] = module.load(described, frozenset({"entailment"})).records()
    assert [segment.text for segment in record.segments] == ["een hond rent", "een dier rent"]
    assert asked == ["conceptnet-assertions-5.7.0.csv.gz", "SICK_NL.txt"]
    with pytest.raises(ValueError, match="'sick' doesn't provide the label topic, only: entailment, language"):
        module.load(described, frozenset({"topic"}))
    assert len(asked) == 2
    with pytest.raises(ValueError, match="no source 'made up', only breaking_nli, dbrd, helpsteer2"):
        module.load(tiny.tasks.data["pairs"], frozenset())
    with pytest.raises(ValueError, match="'sick' is in en, nl, not in fr"):
        module.load(replace(described, language="fr"), frozenset())
    both = module.load(replace(described, language="all"), frozenset({"language"}))
    assert both.values("language") == ("dutch", "english")
    assert {name: len(records) for name, records in both.splits.items()} == {"train": 2, "dev": 0, "test": 0}


def test_word_overlap_knows_the_negations_of_every_language(dataset: Dataset, tiny: RunSettings) -> None:
    """The baseline also works when all languages are read together."""
    described = {name: replace(data, language="all") for name, data in tiny.tasks.data.items()}
    [made] = prepare(replace(tiny, tasks=replace(tiny.tasks, data=described)), read=lambda *_: dataset).values()
    assert "word overlap" in made.references


@pytest.mark.parametrize("source", sorted(module.CORPORA))
def test_every_dataset_can_be_opened_in_its_languages(source: str, tiny: RunSettings) -> None:
    """Nothing is read yet, so a label that isn't there is refused first."""
    for language in module.CORPORA[source].languages:
        described = replace(tiny.tasks.data["pairs"], source=source, language=language)
        with pytest.raises(ValueError, match="doesn't provide the label nonsense"):
            module.load(described, frozenset({"nonsense"}))


@pytest.mark.skipif("CASPR_DATA" not in os.environ, reason="needs all files, with the folder of the manifest")
@pytest.mark.spec("TREEBANKS-3", "INFERENCE-2", "READING-5")
@pytest.mark.parametrize("source", ["xnli", "treebanks", "xquad"])
def test_nothing_is_dropped_from_the_real_files(
    source: str, monkeypatch: pytest.MonkeyPatch, tiny: RunSettings
) -> None:
    """And in a dataset of translations, every language has the same splits."""
    monkeypatch.setattr(module, "DATA", Path(os.environ["CASPR_DATA"]))
    sizes = set()
    for language in module.CORPORA[source].languages:
        described = replace(tiny.tasks.data["pairs"], source=source, language=language)
        dataset = module.load(described, frozenset())
        assert not dataset.dropped
        sizes.add(tuple(tuple(one.origin.position for one in records) for records in dataset.splits.values()))
    assert len(sizes) == (len(module.CORPORA["treebanks"].languages) if source == "treebanks" else 1)


@pytest.mark.spec("CONFIG-20")
def test_long_texts_can_be_left_out(monkeypatch: pytest.MonkeyPatch, tiny: RunSettings, tmp_path: Path) -> None:
    """The limit holds for every single text, and says how many are dropped."""
    lines = [
        {"prompt": prompt, "response": response, **dict.fromkeys(CRITERIA, 3)}
        for prompt, responses in (("Hi", ("Hey", "Hello")), ("Bye", ("Goodbye!", "See you")))
        for response in responses
    ]
    path, empty = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    path.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    empty.touch()
    monkeypatch.setattr(module, "fetch", lambda source, _: path if "train" in source.address else empty)
    described = replace(tiny.tasks.data["pairs"], source="helpsteer2", language="en")
    assert len(module.load(described, frozenset({"correctness"})).records()) == 2
    shorter = module.load(replace(described, longest=7), frozenset({"correctness"}))
    assert [record.segments[0].text for record in shorter.records()] == ["Hi"]
    assert [drop.reason for drop in shorter.dropped] == ["not 1 to 7 characters"]
    with pytest.raises(ValueError, match="longest has to be at least 1, got 0"):
        replace(described, longest=0)


def on_data(kind: str, **own: object) -> OneTask:
    """A task on the made-up pairs."""
    return TypeAdapter[OneTask](OneTask).validate_python(
        {"kind": kind, "data": "pairs", "metric": "accuracy", **own}, strict=False
    )


def with_more_labels(dataset: Dataset) -> Dataset:
    """The same pairs, with one label of every kind: a rank per segment, a text, and a word."""
    more = (
        Label("quality", Rank(1), At(0)),
        Label("quality", Rank(2), At(1)),
        Label("translation", Text("ja", frozenset({Token(language="dutch")}))),
        Label("animal", Choice("yes"), At(0, 2, 5)),
    )
    return Dataset(
        splits={
            split: tuple(replace(record, labels=(*record.labels, *more)) for record in records)
            for split, records in dataset.splits.items()
        }
    )


@pytest.mark.spec("TASKS-1", "RECORDS-2", "CONFIG-19")
def test_one_model_learns_all_kinds_of_tasks(dataset: Dataset, tiny: RunSettings) -> None:
    """Supervised and self-supervised on the same records, which are read once, and a task about words."""
    changes = {change: on_data("changed or not", change=change) for change in CHANGES}
    ways: dict[str, dict[str, int]] = {"one at a time": {}, "all at once": {"spare": 1}, "in rounds": {"spare": 1}}
    written = {
        way: on_data("text", concept="translation", expects=("language:dutch",), producer={"kind": way, **more})
        for way, more in ways.items()
    }
    named = {
        **tiny.tasks.named,
        **changes,
        "hidden": on_data("hidden character", share=0.1),
        "hidden word": on_data("hidden word", known=("language",)),
        "space": on_data("missing space"),
        "order": on_data("order", metric="pairs in order"),
        "quality": on_data("rank", concept="quality", low="bad", high="good", metric="pairs in order"),
        **written,
        "animal": on_data("label", concept="animal", asked_of="word", candidates=("yes", "no"), otherwise="no"),
        "is a": IS_A,
    }
    unused = {"unused": replace(tiny.tasks.data["pairs"], source="nowhere")}
    settings = replace(tiny, tasks=replace(tiny.tasks, data={**tiny.tasks.data, **unused}, named=named))
    asked = []

    def read(described: DataSettings, needs: frozenset[str]) -> Dataset:
        asked.append((described.source, needs))
        return with_more_labels(dataset)

    tasks = prepare(settings, read=read)
    trained = train(tasks, settings, look=quiet)
    assert asked == [("made up", frozenset({"entailment", "language", "quality", "translation", "animal"}))]
    assert set(tasks) == set(named)
    for name, task in tasks.items():
        assert 0 <= trained.score(task, "test") <= 100, name
        assert ("most common answer" in task.references) == (name not in {"order", "quality"})


@pytest.mark.spec("TASKS-2", "RECORDS-2")
def test_no_task_sees_a_text_of_another_split(dataset: Dataset, tiny: RunSettings) -> None:
    """Also not in random words. Every split has its own letters here."""
    letters: dict[Split, str] = {"train": "abc", "dev": "klm", "test": "xyz"}
    splits = {
        split: tuple(
            replace(record, segments=(Segment(name="text", text=f"{one}{two}{one} {two}{one}{one} {two}{two}{one}"),))
            for record, (one, two) in zip(dataset.records(), itertools.permutations(own, 2), strict=False)
        )
        for split, own in letters.items()
    }
    named = {
        **{change: on_data("changed or not", change=change) for change in CHANGES},
        "hidden": on_data("hidden character", share=0.1),
        "space": on_data("missing space"),
    }
    settings = replace(tiny, tasks=replace(tiny.tasks, named=named))
    for name, task in prepare(settings, read=lambda *_: Dataset(splits=splits)).items():
        for split, own in letters.items():
            read = {one.token for example in task.splits[split] for one in example.input.tokens}
            assert {token.value for token in read if token.key == "character"} <= {*own, " "}, name


@pytest.mark.spec("RECORDS-4")
def test_a_task_can_use_fewer_records(dataset: Dataset, tiny: RunSettings) -> None:
    """Only of the split that it is asked for. More than there are is an error."""
    task = tiny.tasks.named["entailment"]
    assert isinstance(task, LabelSettings)

    def made(**records: int) -> TaskData:
        named = {"entailment": replace(task, **records)}  # type: ignore[arg-type]
        return prepare(replace(tiny, tasks=replace(tiny.tasks, named=named)), read=lambda *_: dataset)["entailment"]

    everything, few = made(), made(train_records=3)
    assert [len(few.splits[split]) for split in ("train", "dev", "test")] == [3, 10, 10]
    assert few.splits["test"] == everything.splits["test"]
    assert all(example in made(train_records=5).splits["train"] for example in few.splits["train"])
    with pytest.raises(ValueError, match="'entailment' asks for 11 records in dev, and there are only 10"):
        made(dev_records=11)
    with pytest.raises(ValueError, match="train_records has to be at least 0, got -1"):
        made(train_records=-1)
    with pytest.raises(ValueError, match="test_records has to be at least 1, got 0"):
        made(test_records=0)


@pytest.mark.spec("CONFIG-30", "PLACEHOLDERS-3", "PLACEHOLDERS-8")
@pytest.mark.parametrize(
    ("kind", "said"),
    [
        ("typed", [SPAN.has_property("animal:yes")]),
        ("generic", [SPAN]),
        ("removed", []),
        ("replaced", []),
    ],
)
def test_words_are_only_taken_out_of_training_texts(
    dataset: Dataset, tiny: RunSettings, kind: Literal["typed", "generic", "removed", "replaced"], said: list[Token]
) -> None:
    """The model is developed and tested on the real texts. A task about the words themselves isn't told their type."""
    entailment = tiny.tasks.named["entailment"]
    assert isinstance(entailment, LabelSettings)
    animal = replace(entailment, concept="animal", space="answer", asked_of="word", otherwise="no", references=())
    redact = RedactSettings(kind=kind, concept="animal", share=1)
    named = {
        "real": entailment,
        "redacted": replace(entailment, redact=redact),
        "animal": replace(animal, redact=redact),
        "only tested": replace(entailment, train_records=0, redact=redact),
    }
    trained, tasks = run(with_more_labels(dataset), replace(tiny, tasks=replace(tiny.tasks, named=named)))
    real, redacted = tasks["real"], tasks["redacted"]
    assert (real.splits["dev"], real.splits["test"]) == (redacted.splits["dev"], redacted.splits["test"])
    assert len(real.splits["train"]) == len(redacted.splits["train"])
    assert not set(real.splits["train"]) & set(redacted.splits["train"]) or kind == "replaced"
    for name, expected in (("redacted", said), ("animal", [SPAN] if said else [])):
        for example in tasks[name].splits["train"]:
            assert [placed.token for placed in example.input.tokens if placed.token.key == SPAN.key][:-2] == expected
    assert redacted.in_round is not None
    assert real.in_round is None
    assert not tasks["only tested"].splits["train"]
    assert 0 <= trained.score(redacted, "test") <= 100


@pytest.mark.spec("CONFIG-30")
def test_words_without_labels_can_not_be_taken_out(dataset: Dataset, tiny: RunSettings) -> None:
    """The data is asked for the labels, also if no task is about them."""
    task = tiny.tasks.named["entailment"]
    assert isinstance(task, LabelSettings)
    named = {"entailment": replace(task, redact=RedactSettings(kind="typed", concept="animal", share=1))}
    asked = []

    def read(_: DataSettings, needs: frozenset[str]) -> Dataset:
        asked.append(needs)
        return dataset

    with pytest.raises(ValueError, match="no words have the label 'animal'"):
        prepare(replace(tiny, tasks=replace(tiny.tasks, named=named)), read=read)
    assert asked == [frozenset({"entailment", "animal"})]


@pytest.mark.spec("CONFIG-27")
@pytest.mark.parametrize("sampler", [None, UniformSettings(kind="uniform", steps=2, watched=2, watch_from=1)])
def test_a_task_can_be_there_to_be_tested_only(dataset: Dataset, tiny: RunSettings, sampler: Mix | None) -> None:
    """It is measured like the others. A run without anything to train on has no rounds."""
    task = tiny.tasks.named["entailment"]
    assert isinstance(task, LabelSettings)
    only = replace(tiny.tasks, sampler=sampler or tiny.tasks.sampler, named={"old": replace(task, train_records=0)})
    trained, tasks = run(dataset, replace(tiny, tasks=replace(only, named={**only.named, "new": task})))
    assert (len(tasks["old"].splits["train"]), len(tasks["old"].splits["test"])) == (0, 10)
    assert not tasks["old"].references  # they learn from training examples too
    assert trained.outcome.progress.steps > 0
    assert 0 <= trained.score(tasks["old"], "test") <= 100
    looks: list[Mapping[str, float]] = []
    nothing = replace(tiny, tasks=only, training=replace(tiny.training, rounds=0))
    outcome = train({"old": tasks["old"]}, nothing, look=lambda _, scores: looks.append(scores)).outcome
    assert (outcome.progress.steps, looks) == (0, [])
    with pytest.raises(ValueError, match="so the number of rounds has to be 0"):
        run(dataset, replace(tiny, tasks=only))


def test_a_task_without_examples_is_an_error(dataset: Dataset, tiny: RunSettings) -> None:
    """Before training, and not when the test is scored."""
    empty = replace(dataset, splits={**dataset.splits, "test": ()})
    with pytest.raises(ValueError, match="'entailment' has no examples in test"):
        prepare(tiny, read=lambda *_: empty)


def test_speed_is_measured_for_every_size(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dataset: Dataset
) -> None:
    """One line per size, with the time for a full run."""
    monkeypatch.setattr(speed, "prepare", lambda settings: prepare(settings, read=lambda *_: dataset))
    monkeypatch.setattr(speed, "SIZES", ((32, 1), (64, 1)))
    speed.main()
    lines = capsys.readouterr().out.splitlines()
    assert [line.partition(" layers")[0] for line in lines] == ["32 x 1", "64 x 1"]
    assert all("40 rounds of SICK in " in line for line in lines)


def test_a_size_that_does_not_fit_is_reported(monkeypatch: pytest.MonkeyPatch, tiny: RunSettings) -> None:
    """The other sizes are still measured."""

    def too_large(*_: object, **__: object) -> None:
        raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(speed, "train", too_large)
    assert speed.measure({}, tiny, sizes=[(16, 1)], examples=1) == ["16 x 1 layers: does not fit"]


class CutOffError(Exception):
    """Something that breaks off training."""


@pytest.mark.spec("FIT-20", "TASKS-11")
@pytest.mark.parametrize("kind", ["everything", "adaptive"])
def test_new_examples_in_every_round_can_be_repeated(
    kind: str, dataset: Dataset, tiny: RunSettings, tmp_path: Path
) -> None:
    """Also after a break. Another seed of the run trains on others, and is tested on the same."""
    named = {
        "typo": on_data("changed or not", change="typo"),
        **tiny.tasks.named,
        "hidden": on_data("hidden character", share=0.2),
    }
    mixed = AdaptiveSettings(kind="adaptive", steps=4, watched=3, watch_from=10, minimum_share=0.3)
    settings = replace(
        tiny,
        tasks=replace(tiny.tasks, named=named, sampler=tiny.tasks.sampler if kind == "everything" else mixed),
        training=replace(tiny.training, rounds=3),
    )

    def prepared(seed: int = 0) -> dict[str, TaskData]:
        return prepare(replace(settings, seed=seed), read=lambda *_: dataset)

    def cut(number: int, _: Mapping[str, float]) -> None:
        if number == 2:
            raise CutOffError

    whole = train(prepared(), settings, look=quiet)
    checkpoint = tmp_path / "run.ckpt"
    with pytest.raises(CutOffError):
        train(prepared(), settings, look=cut, checkpoint=checkpoint)
    resumed = train(prepared(), settings, look=quiet, checkpoint=checkpoint)
    weights, same = (one.predictor.model.state_dict() for one in (whole, resumed))
    assert all(torch.equal(weights[name], same[name]) for name in weights)
    one, other = prepared()["typo"].splits, prepared(seed=1)["typo"].splits
    assert one["train"] != other["train"]
    assert one["test"] == other["test"]


@pytest.mark.spec("FIT-20")
def test_with_new_examples_something_is_always_left_to_learn(dataset: Dataset, tiny: RunSettings) -> None:
    """Even for a task so easy that a round gives no loss anymore. Every round has other examples."""
    task = on_data("changed or not", change="random characters")
    settings = replace(
        tiny, tasks=replace(tiny.tasks, named={"random": task}), training=replace(tiny.training, rounds=60)
    )
    tasks = prepare(settings, read=lambda *_: dataset)
    in_round = tasks["random"].in_round
    assert in_round is not None
    assert in_round(1)(0) != in_round(2)(0) or in_round(1)(1) != in_round(2)(1)
    assert train(tasks, settings, look=quiet).outcome.reason == "rounds"
