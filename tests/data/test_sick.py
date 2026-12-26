"""Tests of reading SICK, on a few made-up lines in its format. The real file is checked separately."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from caspr.data.pairs import Dataset, Language, pair_examples
from caspr.data.segments import SegmentInput
from caspr.data.sick import read_sick
from caspr.data.splits import SplitPlan

PLAN = SplitPlan(kind="random", items="all", train=60, dev=20, test=20, seed=0)
HEADER = "pair_ID sentence_A sentence_B entailment_label sentence_A_original sentence_B_original SemEval_set"
ROWS = (
    ("1", "Een hond rent", "Een dier rent", "ENTAILMENT", "A dog runs ", "An animal runs", "TRAIN"),
    ("2", "Een hond rent", "Geen hond rent", "CONTRADICTION", "A dog runs", "No dog runs", "TRIAL"),
    ("5", "Een hond rent", "Een kat slaapt", "NEUTRAL", "A dog runs", 'A "cat" sleeps', "TEST"),
    ("6", "Een hond rent", "Een kat slaapt", "MAYBE", "A dog runs", "A cat sleeps", "TEST"),
    ("7", "Een hond rent", "Een kat slaapt", "NEUTRAL", " ", "A cat sleeps", "TEST"),
)


def read(folder: Path, language: Language) -> Dataset:
    """Write the lines to a file, and read them."""
    path = folder / "sick.txt"
    path.write_text("\n".join("\t".join(row) for row in (HEADER.split(), *ROWS)), encoding="utf-8")
    return read_sick(path, language=language, split=PLAN)


@pytest.mark.spec("SICK-3")
def test_pairs_keep_their_origin(tmp_path: Path) -> None:
    """Each pair knows its line, the header being line 1. Quotes are part of the text."""
    pairs = read(tmp_path, "en").pairs
    found = [(p.origin.item, p.origin.line, p.premise, p.hypothesis, p.answer.value) for p in pairs]
    assert found == [
        ("1", 2, "a dog runs", "an animal runs", "entailment"),
        ("2", 3, "a dog runs", "no dog runs", "contradiction"),
        ("5", 4, "a dog runs", 'a "cat" sleeps', "neutral"),
    ]


@pytest.mark.spec("SICK-4")
def test_unusable_lines_are_dropped_and_reported(tmp_path: Path) -> None:
    """All five lines are in the report, as a pair or with a reason."""
    dataset = read(tmp_path, "en")
    assert [(d.origin.item, d.origin.line, d.reason) for d in dataset.dropped] == [
        ("6", 5, "unknown label"),
        ("7", 6, "empty text"),
    ]
    assert dataset.report().splitlines() == [
        "5 lines, 3 pairs, 2 dropped",
        "en train contradiction: 1",
        "en train entailment: 1",
        "en train neutral: 1",
        "en dropped, empty text: 1",
        "en dropped, unknown label: 1",
    ]


@pytest.mark.spec("SICK-2")
def test_translations_share_item_split_and_answer(tmp_path: Path) -> None:
    """So a Dutch pair can't be in training while its English version is in the test."""
    english, dutch = (
        {pair.origin.item: (pair.split, pair.answer) for pair in read(tmp_path, language).pairs}
        for language in ("en", "nl")
    )
    assert english.items() <= dutch.items()


def test_examples_come_in_the_order_of_their_pairs(tmp_path: Path) -> None:
    """The text of every example is that of the pair at the same place."""
    pairs = read(tmp_path, "nl").pairs
    examples = pair_examples(pairs, build=SegmentInput())
    texts = [
        "".join(placed.token.value for placed in example.request.input.tokens if placed.token.key == "character")
        for example in examples
    ]
    assert texts == [pair.premise + pair.hypothesis for pair in pairs]
    assert [example.answer for example in examples] == [pair.answer for pair in pairs]


@pytest.mark.spec("SICK-5")
def test_a_sentence_in_one_language_connects_pairs_in_all(tmp_path: Path) -> None:
    """All lines share a Dutch sentence, so the English pairs stay together as well."""
    assert {pair.split for pair in read(tmp_path, "en").pairs} == {"train"}


@pytest.mark.spec("SICK-6")
def test_only_what_the_plan_takes_is_read(tmp_path: Path) -> None:
    """The same lines in both languages. A line that isn't taken is not in the report either."""
    path = tmp_path / "sick.txt"
    read(tmp_path, "en")
    plan = replace(PLAN, items=3)
    english, dutch = read_sick(path, language="en", split=plan), read_sick(path, language="nl", split=plan)
    taken = [
        {pair.origin.item for pair in dataset.pairs} | {line.origin.item for line in dataset.dropped}
        for dataset in (english, dutch)
    ]
    assert taken[0] == taken[1]
    assert len(taken[0]) == 3


@pytest.mark.spec("SICK-2", "SICK-5")
@pytest.mark.skipif("CASPR_SICK" not in os.environ, reason="needs the real file, with its path in CASPR_SICK")
def test_the_real_file_is_split_by_sentence() -> None:
    """No pair is lost, no sentence is in two splits, and the languages have the same items, splits and answers."""
    english, dutch = (
        read_sick(Path(os.environ["CASPR_SICK"]), language=language, split=PLAN) for language in ("en", "nl")
    )
    for dataset in (english, dutch):
        assert not dataset.dropped
        parts = [dataset.split(name) for name in ("train", "dev", "test")]
        assert [len(part) for part in parts] == [5907, 1965, 1968]
        sentences = [{text for pair in part for text in (pair.premise, pair.hypothesis)} for part in parts]
        assert sum(map(len, sentences)) == len(set.union(*sentences))
    assert [(p.origin.item, p.split, p.answer) for p in english.pairs] == [
        (p.origin.item, p.split, p.answer) for p in dutch.pairs
    ]
