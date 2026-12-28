"""Tests of reading MASSIVE, on a small archive of the same form. The numbers are checked on the real file."""

import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from caspr.core.tokens import Token
from caspr.data.adapters import read_together
from caspr.data.massive import LOCALES, massive
from caspr.data.records import At, Choice, Dataset, Label, Language, Text
from caspr.data.splits import SplitPlan

PLAN = SplitPlan(train=60, dev=20, test=20, seed=0)
DUTCH = [
    ("0", "alarm_set", "Maak me deze week wakker ", "Maak me [date : deze week] wakker "),
    ("1", "play_music", "speel jazz", "speel [genre : jazz]"),
    ("2", "play_music", "speel rock", "speel [genre : pop]"),
]
CHINESE = [
    ("0", "alarm_set", "这周五点叫我起床", "[date : 这周] [time : 五点] 叫我起床"),
    ("1", "play_music", "播放爵士乐", "播放爵士乐"),
    ("2", "play_music", "播放摇滚乐", "播放摇滚乐"),
]


def archive(folder: Path, *, without: str = "") -> Path:
    """An archive with these requests. Languages that are not written out repeat the Dutch ones."""
    path = folder / "massive.tar.gz"
    with tarfile.open(path, "w:gz") as file:
        for language, locale in LOCALES.items():
            if locale == without:
                continue
            rows = [
                {"id": name, "intent": intent, "scenario": intent[:5], "utt": text, "annot_utt": marked}
                for name, intent, text, marked in (CHINESE if language == "zh" else DUTCH)
            ]
            content = "\n".join(map(json.dumps, rows)).encode()
            member = tarfile.TarInfo(f"1.1/data/{locale}.jsonl")
            member.size = len(content)
            file.addfile(member, io.BytesIO(content))
        file.addfile(tarfile.TarInfo("1.1/LICENSE"))
    return path


def read(folder: Path, language: Language) -> Dataset:
    """The requests of the small archive."""
    return massive(lambda: archive(folder), language=language).read(PLAN)


@pytest.mark.spec("MASSIVE-1", "MASSIVE-4", "MASSIVE-5")
def test_a_request_with_everything_that_is_known(tmp_path: Path) -> None:
    """The place of a slot is that in the clean text."""
    dataset = read(tmp_path, "nl")
    [first] = [record for record in dataset.records() if record.origin.name == "0"]
    assert [(one.name, one.text) for one in first.segments] == [("request", "maak me deze week wakker")]
    translations = first.about("translation")
    assert set(first.labels) - set(translations) == {
        Label("intent", Choice("alarm_set")),
        Label("scenario", Choice("alarm")),
        Label("slot", Choice("date"), At(0, 8, 17)),
        Label("language", Choice("dutch")),
    }
    assert [(drop.origin.name, drop.reason) for drop in dataset.dropped] == [("2", "slots of another text")]


@pytest.mark.spec("MASSIVE-6")
def test_a_request_has_its_translations(tmp_path: Path) -> None:
    """Each says in which language it is. The request itself is not one of them."""
    [first] = [record for record in read(tmp_path, "nl").records() if record.origin.name == "0"]
    found = {label.answer for label in first.about("translation")}
    assert len(found) == len(LOCALES) - 1
    assert Text("这周五点叫我起床", frozenset({Token(language="chinese")})) in found
    assert Text("maak me deze week wakker", frozenset({Token(language="dutch")})) not in found


@pytest.mark.spec("MASSIVE-2")
def test_slots_without_spaces_around_them(tmp_path: Path) -> None:
    """The third and fourth character are the time."""
    [first] = [record for record in read(tmp_path, "zh").records() if record.origin.name == "0"]
    assert first.about("slot") == (
        Label("slot", Choice("date"), At(0, 0, 2)),
        Label("slot", Choice("time"), At(0, 2, 4)),
    )


@pytest.mark.spec("MASSIVE-3")
def test_a_request_belongs_with_its_translations(tmp_path: Path) -> None:
    """Whichever language is read."""
    for language in ("nl", "zh"):
        [first] = [record for record in read(tmp_path, language).records() if record.origin.name == "0"]
        assert first.belongs_with == {"maak me deze week wakker", "这周五点叫我起床"}


@pytest.mark.spec("MASSIVE-7")
def test_the_language_can_be_asked(tmp_path: Path) -> None:
    """Translations are in one split here too, and each says in which language it is."""
    path = archive(tmp_path)
    both = read_together([massive(lambda: path, language=language) for language in ("nl", "zh")], PLAN)
    assert both.values("language") == ("chinese", "dutch")
    for records in both.splits.values():
        languages = [
            {one.origin.name for one in records if one.about("language")[0].answer == Choice(said)}
            for said in ("chinese", "dutch")
        ]
        assert languages[0] - {"2"} == languages[1]


def test_an_archive_without_a_language_is_refused(tmp_path: Path) -> None:
    """The splits would be different ones."""
    with pytest.raises(ValueError, match="has no requests for fi-FI"):
        massive(lambda: archive(tmp_path, without="fi-FI"), language="nl").read(PLAN)


@pytest.mark.spec("MASSIVE-3", "MASSIVE-5")
@pytest.mark.skipif("CASPR_MASSIVE" not in os.environ, reason="needs the real file, with its path in CASPR_MASSIVE")
def test_the_real_requests() -> None:
    """Every translation is in the split of the others, and no text is in two splits."""
    plan = SplitPlan(train=60, dev=20, test=20, seed=0, stratified_by="intent")
    names = []
    for language in ("nl", "zh"):
        dataset = massive(lambda: Path(os.environ["CASPR_MASSIVE"]), language=language).read(plan)
        assert not dataset.dropped
        assert [len(records) for records in dataset.splits.values()] == [9965, 3275, 3281]
        train, dev, test = ({one.segments[0].text for one in records} for records in dataset.splits.values())
        assert not (train & dev | train & test | dev & test)
        names.append([[one.origin.name for one in records] for records in dataset.splits.values()])
    assert names[0] == names[1]
