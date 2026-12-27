"""Tests of reading SICK, on a few made-up lines in its format. The real file is checked separately."""

import os
from pathlib import Path

import pytest

from caspr.data.records import Choice, Dataset, Label, Language
from caspr.data.sick import sick
from caspr.data.splits import Split, SplitPlan

PLAN = SplitPlan(train=60, dev=20, test=20, seed=0)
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
    return sick(lambda: path, language=language).read(PLAN)


def known(dataset: Dataset) -> dict[Split, list[tuple[str | None, tuple[Label, ...]]]]:
    """What should be the same in all languages."""
    return {
        split: [(record.origin.name, record.about("entailment")) for record in records]
        for split, records in dataset.splits.items()
    }


@pytest.mark.spec("SICK-3")
def test_pairs_keep_their_origin(tmp_path: Path) -> None:
    """Each pair knows its number and its position in the file. Quotes are part of the text."""
    found = [
        (one.origin.name, one.origin.position, *(segment.text for segment in one.segments), one.labels)
        for one in read(tmp_path, "en").records()
    ]
    english = Label("language", Choice("english"))
    assert found == [
        ("1", 0, "a dog runs", "an animal runs", (Label("entailment", Choice("entailment")), english)),
        ("2", 1, "a dog runs", "no dog runs", (Label("entailment", Choice("contradiction")), english)),
        ("5", 2, "a dog runs", 'a "cat" sleeps', (Label("entailment", Choice("neutral")), english)),
    ]


@pytest.mark.spec("SICK-4")
def test_unusable_lines_are_dropped_and_reported(tmp_path: Path) -> None:
    """All five lines are in the report, as a pair or with a reason."""
    dataset = read(tmp_path, "en")
    assert [(d.origin.name, d.origin.position, d.reason) for d in dataset.dropped] == [
        ("6", 3, "unknown entailment"),
        ("7", 4, "empty text"),
    ]
    assert dataset.report().splitlines() == [
        "3 records, 2 dropped",
        "train: 3",
        "dev: 0",
        "test: 0",
        "train entailment contradiction: 1",
        "train entailment entailment: 1",
        "train entailment neutral: 1",
        "train language english: 3",
        "dropped, empty text: 1",
        "dropped, unknown entailment: 1",
    ]


@pytest.mark.spec("SICK-2", "SICK-5")
def test_all_languages_have_the_same_records_splits_and_labels(tmp_path: Path) -> None:
    """A line that can't be used in one language is dropped in all. All lines share a Dutch sentence."""
    english, dutch = (read(tmp_path, language) for language in ("en", "nl"))
    assert known(english) == known(dutch)
    assert [len(records) for records in english.splits.values()] == [3, 0, 0]


@pytest.mark.spec("SICK-2", "SICK-5")
@pytest.mark.skipif("CASPR_SICK" not in os.environ, reason="needs the real file, with its path in CASPR_SICK")
def test_the_real_file_is_split_by_sentence() -> None:
    """No pair is lost, no sentence is in two splits, and the languages have the same records, splits and answers."""
    english, dutch = (
        sick(lambda: Path(os.environ["CASPR_SICK"]), language=language).read(PLAN) for language in ("en", "nl")
    )
    for dataset in (english, dutch):
        assert not dataset.dropped
        assert [len(records) for records in dataset.splits.values()] == [5907, 1965, 1968]
        sentences = [
            {segment.text for record in records for segment in record.segments} for records in dataset.splits.values()
        ]
        assert sum(map(len, sentences)) == len(set.union(*sentences))
    assert known(english) == known(dutch)


def test_a_language_that_sick_does_not_have_is_refused(tmp_path: Path) -> None:
    """Before the file is asked for."""
    with pytest.raises(ValueError, match="SICK is read in en and nl, not in fr"):
        sick(lambda: tmp_path, language="fr")
