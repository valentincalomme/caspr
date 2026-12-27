"""Tests of reading HelpSteer2 and HelpSteer3, on small files of the same form. The numbers are checked on real ones."""

import gzip
import json
import os
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import pytest

from caspr.core.requests import Rank
from caspr.data.adapters import Length
from caspr.data.helpsteer import CRITERIA, helpsteer2, helpsteer3
from caspr.data.records import At, Choice, Dataset, Label
from caspr.data.splits import SplitPlan
from caspr.data.tasks import Task

PLAN = SplitPlan(train=60, dev=20, test=20, seed=0)
QUALITY = Task(concept="preference", answer=Rank, asked_of="segment", candidates=("worse", "better"))


def save(folder: Path, *files: Sequence[Mapping[str, object]]) -> list[Path]:
    """Compressed files with one object per line."""
    paths = [folder / f"{number}.jsonl.gz" for number in range(len(files))]
    for path, lines in zip(paths, files, strict=True):
        path.write_bytes(gzip.compress("\n".join(map(json.dumps, lines)).encode()))
    return paths


def answer(prompt: str, response: str, score: int) -> dict[str, object]:
    """A line of HelpSteer2, with one score for everything."""
    return {"prompt": prompt, "response": response, **dict.fromkeys(CRITERIA, score)}


def comparison(prompt: str, preferred: int, *, language: str = "english", turns: int = 1) -> dict[str, object]:
    """A line of HelpSteer3."""
    return {
        "domain": "general",
        "language": language,
        "context": [{"role": "user", "content": prompt}] * turns,
        "response1": f"First, {prompt}",
        "response2": f"Second, {prompt}",
        "overall_preference": preferred,
    }


@pytest.mark.spec("HELPSTEER-1", "HELPSTEER-2", "HELPSTEER-3")
def test_two_answers_with_their_scores(tmp_path: Path) -> None:
    """The second file goes on after the first."""
    paths = save(
        tmp_path,
        [answer("What is 2 + 2?", "Four.", 4), answer("What is 2 + 2?", "Five.", 1)],
        [answer("Hi", "Hello", 2), answer("Hi", "Hey", 2)],
    )
    dataset = helpsteer2(lambda: paths, language="en").read(PLAN)
    assert len(dataset.records()) == 2
    [record] = [one for one in dataset.records() if one.origin.position == 0]
    assert [(one.name, one.text) for one in record.segments] == [
        ("prompt", "What is 2 + 2?"),
        ("answer", "Four."),
        ("answer", "Five."),
    ]
    for criterion in CRITERIA:
        assert record.about(criterion) == (
            Label(criterion, Choice("4", then=(("3",), ("2",), ("1",), ("0",))), At(1)),
            Label(criterion, Rank(4), At(1)),
            Label(criterion, Choice("1", then=(("0", "2"), ("3",), ("4",))), At(2)),
            Label(criterion, Rank(1), At(2)),
        )
    assert record.about("language") == (Label("language", Choice("english")),)


@pytest.mark.spec("HELPSTEER-6")
def test_what_cannot_be_used_is_dropped(tmp_path: Path) -> None:
    """A conversation, and a score that does not exist."""
    talk = "Hi\n<extra_id_1>Assistant\nHello\n<extra_id_1>User\nBye"
    [path] = save(
        tmp_path, [answer(talk, "Bye", 4), answer(talk, "See you", 4), answer("Hi", "Hey", 9), answer("Hi", "Yo", 1)]
    )
    dataset = helpsteer2(lambda: [path], language="en").read(PLAN)
    assert [drop.reason for drop in dataset.dropped] == ["several turns", "unknown helpfulness"]
    [path] = save(tmp_path, [comparison("Hi", 1, turns=3)])
    assert [drop.reason for drop in helpsteer3(lambda: [path], language="en").read(PLAN).dropped] == ["several turns"]


def test_answers_without_a_partner_are_refused(tmp_path: Path) -> None:
    """Otherwise answers to different prompts would be compared."""
    for lines in ([answer("Hi", "Hey", 1)], [answer("Hi", "Hey", 1), answer("Bye", "See you", 1)]):
        corpus = helpsteer2(partial(save, tmp_path, lines), language="en")
        with pytest.raises(ValueError, match="two lines that follow each other"):
            corpus.read(PLAN)


@pytest.mark.spec("HELPSTEER-4")
@pytest.mark.parametrize(("preferred", "ranks"), [(-3, [1, 0]), (1, [0, 1]), (0, [])])
def test_the_preferred_answer_ranks_higher(tmp_path: Path, preferred: int, ranks: list[int]) -> None:
    """Nothing is asked without a preference."""
    paths = save(tmp_path, [comparison("Hi", preferred)])
    [record] = helpsteer3(lambda: paths, language="en").read(PLAN).records()
    assert QUALITY.places(record) == [(At(number), Rank(rank)) for number, rank in enumerate(ranks, start=1)]


@pytest.mark.spec("HELPSTEER-5")
def test_one_language_at_a_time(tmp_path: Path) -> None:
    """The language of code is that of the code."""
    paths = save(tmp_path, [comparison(one, 1, language=one) for one in ("english", "dutch", "python")])
    [record] = helpsteer3(lambda: paths, language="nl").read(PLAN).records()
    assert record.segments[0].text == "dutch"
    with pytest.raises(ValueError, match="HelpSteer3 is read in en, nl, fr, de, es, zh, ja, not in fi"):
        helpsteer3(lambda: paths, language="fi")
    with pytest.raises(ValueError, match="HelpSteer2 is only in en, not in nl"):
        helpsteer2(lambda: paths, language="nl")


@pytest.mark.skipif("CASPR_HELPSTEER" not in os.environ, reason="needs the real files, in the folder CASPR_HELPSTEER")
def test_the_real_answers() -> None:
    """The numbers in the spec."""
    folder = Path(os.environ["CASPR_HELPSTEER"])
    second = [folder / name for name in ("c0d7e91d738d-train.jsonl.gz", "610eeb528949-validation.jsonl.gz")]
    third = [folder / name for name in ("32b52e1d378f-train.jsonl.gz", "cd0d8b6efd78-validation.jsonl.gz")]
    scored = helpsteer2(lambda: second, language="en").read(PLAN)
    compared = helpsteer3(lambda: third, language="en").read(PLAN)
    assert [_count(scored, longest) for longest in (500, 1000, None)] == [468, 1323, 7565]
    assert [_count(compared, longest) for longest in (500, 1000, None)] == [984, 2441, 12043]


def _count(dataset: Dataset, longest: int | None) -> int:
    return sum(Length(at_most=longest).keep(record) for record in dataset.records())
