"""Tests of reading the datasets that need little more than a list of their fields. Every file here is made up."""

import json
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]
import pytest
from pyarrow import parquet

from caspr.core.tokens import Token
from caspr.data.adapters import Corpus
from caspr.data.entities import multinerd
from caspr.data.inference import TRANSLATED, breaking_nli, xnli
from caspr.data.inflection import inflection, noun_genders, treebank_nouns
from caspr.data.manifest import Files
from caspr.data.meanings import noun_kinds, word_senses
from caspr.data.opinions import dbrd, multipico, toxicity, tweets
from caspr.data.programs import ENOUGH, program_pairs, program_parts, programs
from caspr.data.reading import ASKED, squad_nl, xquad
from caspr.data.records import Choice, Label, Record, Text
from caspr.data.splits import SplitPlan
from caspr.data.tasks import Task
from caspr.data.treebanks import treebank
from caspr.data.wordnet import Meaning, Wordnet

type Rows = Sequence[Mapping[str, object]]

PLAN = SplitPlan(train=60, dev=20, test=20, seed=0)


def table(path: Path, rows: Rows) -> Path:
    """Save it as most datasets on Hugging Face are."""
    parquet.write_table(pa.Table.from_pylist([dict(row) for row in rows]), path)
    return path


def lines(path: Path, rows: Rows) -> Path:
    """Save one object per line."""
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


def files(folder: Path, save: Callable[[Path, Rows], Path], rows: Callable[[str], Rows]) -> Files:
    """Give every name in the manifest a file with these rows."""
    return lambda name: save(folder / name.replace("/", "_"), rows(name))


def only(part: str, *rows: Mapping[str, object]) -> Callable[[str], Rows]:
    """Put everything in one of the files, because all of them are read."""
    return lambda name: rows if part in name else ()


def read(corpus: Corpus) -> list[Record]:
    """Everything, in the order of the source."""
    return sorted(corpus.read(PLAN).records(), key=lambda record: record.origin.position)


def reasons(corpus: Corpus) -> list[str]:
    """Why records are dropped."""
    return [drop.reason for drop in corpus.read(PLAN).dropped]


def answers(record: Record, concept: str) -> list[str]:
    """The values of one concept."""
    return [str(label.answer.value) for label in record.about(concept)]


def stretches(record: Record, concept: str) -> list[tuple[str, str]]:
    """What is said about which part of the text."""
    found = []
    for label in record.about(concept):
        assert label.at is not None
        found.append((record.segments[label.at.segment].text[label.at.start : label.at.end], str(label.answer.value)))
    return found


def pair(name: str) -> Rows:
    """One pair in every language, in the test part."""
    language = name.split("/")[1]
    return [{"premise": f"a dog {language}", "hypothesis": f"a pet {language}", "label": 0}] if "test" in name else []


@pytest.mark.spec("INFERENCE-1", "INFERENCE-2")
def test_a_pair_of_xnli_belongs_with_its_translations(tmp_path: Path) -> None:
    """So it gets the same split in every language."""
    [french] = read(xnli(files(tmp_path, table, pair), language="fr"))
    assert [(one.name, one.text) for one in french.segments] == [("premise", "a dog fr"), ("hypothesis", "a pet fr")]
    assert french.labels == (Label("entailment", Choice("entailment")), Label("language", Choice("french")))
    assert french.belongs_with == {f"a {animal} {one}" for one in TRANSLATED for animal in ("dog", "pet")}


@pytest.mark.spec("INFERENCE-3")
def test_lines_about_other_pairs_are_refused(tmp_path: Path) -> None:
    """Then the translations are not next to each other."""

    def rows(name: str) -> Rows:
        return [{**row, "label": 2} if "/hi/" in name else row for row in pair(name)]

    with pytest.raises(ValueError, match="in hi and en are about other pairs"):
        read(xnli(files(tmp_path, table, rows), language="en"))


@pytest.mark.spec("INFERENCE-1", "INFERENCE-4")
def test_a_pair_of_breaking_nli_has_a_category(tmp_path: Path) -> None:
    """It is in an archive."""
    line = {"sentence1": "A red car.", "sentence2": "A blue car.", "gold_label": "contradiction", "category": "colors"}
    with zipfile.ZipFile(tmp_path / "archive.zip", "w") as archive:
        archive.writestr("data/dataset.jsonl", json.dumps(line) + "\r\n")
    [record] = read(breaking_nli(lambda _: tmp_path / "archive.zip", language="en"))
    assert [segment.text for segment in record.segments] == ["A red car.", "A blue car."]
    assert answers(record, "entailment") == ["contradiction"]
    assert answers(record, "category") == ["colors"]


@pytest.mark.spec("OPINIONS-1", "OPINIONS-2", "OPINIONS-4")
def test_texts_with_one_opinion(tmp_path: Path) -> None:
    """A review, tweets with a code in them, and a toxic message."""
    review = only("train", {"text": "Mooi boek", "label": 1})
    [record] = read(dbrd(files(tmp_path, table, review), language="nl"))
    assert (record.segments[0].text, answers(record, "sentiment")) == ("Mooi boek", ["positive"])
    tweet = only("english/test", {"text": "don\\u2019t ", "label": "1"}, {"text": "no", "label": "0"})
    first, second = read(tweets(files(tmp_path, lines, tweet), language="en"))
    assert (first.segments[0].text, answers(first, "sentiment")) == ("don\u2019t", ["neutral"])
    assert answers(second, "sentiment") == ["negative"]
    message = only("de-", {"text": "Blöd", "toxic": 1})
    [record] = read(toxicity(files(tmp_path, table, message), language="de"))
    assert answers(record, "toxicity") == ["yes"]


@pytest.mark.spec("OPINIONS-3")
def test_irony_is_what_most_people_say(tmp_path: Path) -> None:
    """Two of three find the first one ironic, and people are divided on the second."""
    path = tmp_path / "irony.csv"
    votes = ["1,a,b,nl", "1,a,b,nl", "0,a,b,nl", "1,a,c,nl", "0,a,c,nl", "0,x,y,en"]
    path.write_text("\n".join(["label,post,reply,language", *votes]), encoding="utf-8")
    corpus = multipico(lambda _: path, language="nl")
    [record] = read(corpus)
    assert [(one.name, one.text) for one in record.segments] == [("post", "a"), ("reply", "b")]
    assert answers(record, "irony") == ["yes"]
    assert reasons(corpus) == ["no irony"]


@pytest.mark.spec("ENTITIES-1", "ENTITIES-2")
def test_entities_of_several_words(tmp_path: Path) -> None:
    """A new one begins at an odd number, and also where the kind changes."""
    sentence = {"tokens": ["Jan", "Jansen", "Piet", "in", "New", "York"], "ner_tags": [1, 2, 1, 0, 6, 6]}
    [record] = read(multinerd(files(tmp_path, lines, only("val_nl", sentence)), language="nl"))
    assert record.segments[0].text == "Jan Jansen Piet in New York"
    found = [("Jan Jansen", "person"), ("Piet", "person"), ("New York", "location")]
    assert stretches(record, "entity") == found
    chinese = {"tokens": ["在", "北", "京"], "ner_tags": [0, 5, 6]}
    [record] = read(multinerd(files(tmp_path, lines, only("test_zh", chinese)), language="zh"))
    assert record.segments[0].text == "在北京"
    assert stretches(record, "entity") == [("北京", "location")]
    with pytest.raises(ValueError, match="needs words and their numbers"):
        read(multinerd(files(tmp_path, lines, only("val_nl", {"tokens": "Jan", "ner_tags": []})), language="nl"))


SENTENCES = """# newpar
# sent_id = one
# text = Il va au bar.
1\tIl\til\tPRON\t_\t_
2\tva\taller\tVERB\t_\t_
3-4\tau\t_\t_\t_\t_
3\tà\tà\tADP\t_\t_
4\tle\tle\tDET\t_\t_
5\tbar\tbar\tNOUN\tSpaceAfter=No\t_
5.1\test\têtre\tAUX\t_\t_
6\t.\t.\tPUNCT\t_\t_

# sent_id = two
# text = Oui
1\tNon\tnon\tINTJ\t_\t_

"""


@pytest.mark.spec("TREEBANKS-1", "TREEBANKS-2", "TREEBANKS-3")
def test_the_class_of_every_word(tmp_path: Path) -> None:
    """Nothing is said about "au", which is two words."""

    def file(name: str) -> Path:
        path = tmp_path / name.rpartition("/")[2]
        path.write_text(SENTENCES if "dev" in name else "", encoding="utf-8")
        return path

    corpus = treebank(file, language="fr")
    [record] = read(corpus)
    assert record.origin.name == "one"
    classes = [("Il", "pronoun"), ("va", "verb"), ("bar", "noun"), (".", "punctuation")]
    assert stretches(record, "word_class") == classes
    assert reasons(corpus) == ["words of another text"]


CASES = """# sent_id = one
# text = Der Hund wartet dort.
1\tDer\tder\tDET\tART\tCase=Nom|Gender=Masc
2\tHund\tHund\tNOUN\tNN\tCase=Nom|Gender=Masc
3\twartet\twarten\tVERB\tVVFIN\tCase=Gen
4\tdort\tdort\tPRON\tX\tCase=Acc,Dat
5\t.\t.\tPUNCT\t$.\t_
"""


@pytest.mark.spec("TREEBANKS-4")
def test_the_case_of_words_in_a_sentence(tmp_path: Path) -> None:
    """Not that of a verb, which some treebanks have too, and not one that is open."""

    def file(name: str) -> Path:
        path = tmp_path / name.rpartition("/")[2]
        path.write_text(CASES if "dev" in name else "", encoding="utf-8")
        return path

    [record] = read(treebank(file, language="de"))
    assert stretches(record, "case") == [("Der", "nominative"), ("Hund", "nominative")]


def question(name: str, answer: str | None, start: int = 0) -> dict[str, object]:
    """A question about a paragraph of three words."""
    found = {"text": [] if answer is None else [answer], "answer_start": [] if answer is None else [start]}
    return {"id": name, "question": "When?", "context": "in 1990s Gent", "answers": found}


@pytest.mark.spec("READING-1", "READING-2", "READING-3", "READING-4")
def test_an_answer_covers_whole_words(tmp_path: Path) -> None:
    """Its place can be one off, and it can be missing."""
    rows = [question("a", "199", 4), question("b", "Gent", 9), question("c", None), question("d", "Brugge")]
    corpus = squad_nl(files(tmp_path, table, only("train", *rows)), language="nl")
    first, second, third = read(corpus)
    assert [segment.name for segment in first.segments] == ["question", "paragraph"]
    assert stretches(first, "answer") == [("1990s", "yes")]
    assert stretches(second, "answer") == [("Gent", "yes")]
    assert not third.about("answer")
    assert reasons(corpus) == ["the answer is not in the paragraph"]
    task = Task(concept="answer", answer=Choice, asked_of="word", otherwise="no")
    assert [answer for _, answer in task.places(first)] == [Choice(one) for one in ("no", "no", "no", "yes", "no")]


@pytest.mark.spec("READING-5")
def test_a_question_of_xquad_belongs_with_its_translations(tmp_path: Path) -> None:
    """The same name is the same question."""

    def rows(name: str) -> Rows:
        language = name.partition("xquad.")[2][:2]
        return [{**question("a", "Gent", 9), "question": f"When, {language}?"}]

    [record] = read(xquad(files(tmp_path, table, rows), language="de"))
    assert record.segments[0].text == "When, de?"
    assert record.belongs_with == {"in 1990s Gent", *(f"When, {one}?" for one in ASKED)}


@pytest.mark.spec("INFLECTION-1", "INFLECTION-2", "INFLECTION-3")
def test_a_word_has_all_its_forms(tmp_path: Path) -> None:
    """The plural is the first form that is one, and a property without a name is left out."""
    path = tmp_path / "deu"
    path.write_text("Hund\tHund\tN;NOM;SG\nHund\tHunde\tN;NOM;PL\n\nHund\tHunden\tN;DAT;PL;NEW\n", encoding="utf-8")
    [record] = read(inflection(lambda _: path, language="de"))
    noun, plural = Token("word_class:noun"), Token("number:plural")
    assert record.about("form")[2] == Label("form", Text("Hunden", frozenset({noun, plural, Token("case:dative")})))
    task = Task(concept="form", answer=Text, expects=frozenset({plural}))
    [(place, answer)] = task.places(record)
    assert (place, answer.value) == (None, "Hunde")


def conjugated(folder: Path, language: str, *lines: str) -> dict[str, set[str]]:
    """The properties of every form of one verb, without what they all have."""
    path = folder / language
    path.write_text("\n".join(f"x\t{line}" for line in lines), encoding="utf-8")
    [record] = read(inflection(lambda _: path, language="en"))
    found: dict[str, set[str]] = {}
    for label in record.about("form"):
        assert isinstance(label.answer, Text)
        said = sorted(str(token).partition(":")[2] for token in label.answer.properties)
        found.setdefault(label.answer.value, set()).add(" ".join(one for one in said if one != "verb"))
    return found


@pytest.mark.spec("INFLECTION-6", "INFLECTION-7")
def test_a_form_of_a_verb_for_each_person(tmp_path: Path) -> None:
    """In English, only one form names a person. In Dutch, the plural is for all three."""
    english = conjugated(tmp_path, "en", "walks\tV;PRS;3;SG", "walked\tV;PST", "walked\tV;V.PTCP;PST")
    persons = [f"{person} indicative" for person in ("first", "second", "third")]
    past = {f"{said} {number} past" for said in persons for number in ("singular", "plural")}
    assert english == {
        "walks": {"indicative present singular third"},
        "walked": {" ".join(sorted(one.split())) for one in past} | {"participle past"},
    }
    dutch = conjugated(tmp_path, "nl", "lopen\tV;IND;PRS;PL", "lope\tV;SBJV;PRS;3;SG")
    assert dutch["lopen"] == {" ".join(sorted(f"{said} plural present".split())) for said in persons}
    assert dutch["lope"] == {"present singular subjunctive third"}


@pytest.mark.spec("INFLECTION-8")
def test_french_has_two_past_tenses(tmp_path: Path) -> None:
    """Neither is called just "past", so they can't be mistaken for each other."""
    forms = ("parlait\tV;IND;PST;3;SG;IPFV", "parla\tV;IND;PST;3;SG;PFV", "parlerait\tV;COND;3;SG")
    assert conjugated(tmp_path, "fr", *forms) == {
        "parlait": {"imperfect indicative singular third"},
        "parla": {"indicative past_historic singular third"},
        "parlerait": {"conditional singular third"},
    }


def noun(form: str, lemma: str, number: str, tag: str = "", more: str = "") -> str:
    """A line of a treebank."""
    return f"1\t{form}\t{lemma}\tNOUN\tN|soort|{tag}\tNumber={number}{more}"


@pytest.mark.spec("INFLECTION-4", "INFLECTION-5")
def test_plurals_from_a_treebank(tmp_path: Path) -> None:
    """Only "dag" is there in both numbers. What is left out would otherwise have been its most common plural."""
    lines = [
        noun("Dag", "dag", "Sing"),
        noun("dag", "dag", "Plur"),
        *[noun("Dagen", "dag", "Plur")] * 2,
        *[noun("dagjes", "dag", "Plur", tag="mv|dim")] * 3,
        *[noun("daagen", "dag", "Plur", more="|Typo=Yes")] * 3,
        noun("kosten", "kost", "Plur"),
        noun("Rode", "Rode", "Sing"),
        noun("Rodes", "Rode", "Plur"),
        noun("monument", "monument", "Sing"),
        noun("oorlogsmonument", "oorlog_monument", "Sing"),
        noun("oorlogsmonumenten", "oorlog_monument", "Plur"),
    ]

    def file(name: str) -> Path:
        path = tmp_path / name.rpartition("/")[2]
        text = "\n".join(["# sent_id = 1", "# text = x", *lines]) if "train" in name else ""
        path.write_text(text, encoding="utf-8")
        return path

    [record] = read(treebank_nouns(file, language="nl"))
    properties = frozenset({Token("word_class:noun"), Token("number:plural")})
    assert record.segments[0].text == "dag"
    assert record.about("form") == (Label("form", Text("dagen", properties)),)


@pytest.mark.spec("INFLECTION-9")
def test_the_gender_of_a_noun(tmp_path: Path) -> None:
    """One mistake in ten doesn't matter, and two do."""

    def file(name: str) -> Path:
        path = tmp_path / name.rpartition("/")[2]
        lines = [
            *[noun("man", "man", "Sing", more="|Gender=Com")] * 9,
            noun("man", "man", "Sing", more="|Gender=Neut"),
            *[noun("huis", "huis", "Sing", more="|Gender=Neut")] * 2,
            *[noun("punt", "punt", "Sing", more="|Gender=Com")] * 8,
            *[noun("punt", "punt", "Sing", more="|Gender=Neut")] * 2,
            noun("dag", "dag", "Sing", more="|Gender=Com,Neut"),
        ]
        text = "\n".join(["# sent_id = 1", "# text = x", *lines]) if "train" in name else ""
        path.write_text(text, encoding="utf-8")
        return path

    found = read(noun_genders(file, language="nl"))
    assert [(one.segments[0].text, *answers(one, "gender")) for one in found] == [("man", "common"), ("huis", "neuter")]


def senses(path: Path, language: str, words: str, concepts: str) -> Files:
    """Save an archive with one sentence in the test set, and an empty dev set."""
    with zipfile.ZipFile(path, "w") as archive:
        for part, sentence, lines in (("dev", "", ""), ("test", f"<sentence>{words}</sentence>", concepts)):
            start = f"xl-wsd/evaluation_datasets/{part}-{language}/{part}-{language}"
            archive.writestr(f"{start}.data.xml", f"<corpus><text>{sentence}</text></corpus>")
            archive.writestr(f"{start}.gold.key.txt", lines)
    return lambda _: path


@pytest.mark.spec("MEANINGS-3", "MEANINGS-4")
def test_the_meanings_of_words_in_a_sentence(tmp_path: Path) -> None:
    """A name of two words is one of them. The verb has two right concepts, so it isn't asked about."""
    words = (
        '<instance id="a">New_York</instance><wf>is</wf><wf>een</wf><instance id="b">stad</instance>'
        '<instance id="c">zien</instance>'
    )
    file = senses(tmp_path / "senses.zip", "nl", words, "a bn:1n\nb bn:2n\nc bn:3v bn:4v\n")
    [record] = read(word_senses(file, language="nl"))
    assert record.segments[0].text == "New York is een stad zien"
    assert stretches(record, "meaning") == [("New York", "bn:1n"), ("stad", "bn:2n")]


@pytest.mark.spec("MEANINGS-3")
def test_chinese_words_have_no_spaces_between_them(tmp_path: Path) -> None:
    """The place still fits the word."""
    file = senses(tmp_path / "senses.zip", "zh", '<wf>我</wf><instance id="a">学习</instance>', "a bn:1v")
    [record] = read(word_senses(file, language="zh"))
    assert record.segments[0].text == "我学习"
    assert stretches(record, "meaning") == [("学习", "bn:1v")]


@pytest.mark.spec("MEANINGS-2")
def test_the_kind_of_a_noun(monkeypatch: pytest.MonkeyPatch) -> None:
    """The word "bank" has two meanings. The kinds are only in the English wordnet."""
    hond, geld, zit = (Meaning(concept=concept, count=0) for concept in ("dog-n", "money-n", "seat-n"))
    wordnets = {
        "wordnet-en": Wordnet(nouns={}, broader={}, kinds={"dog-n": "animal"}),
        "wordnet-nl": Wordnet(nouns={"hond": (hond, hond), "bank": (geld, zit)}, broader={}),
    }
    monkeypatch.setattr("caspr.data.meanings.read_wordnet", lambda path: wordnets[path.name])
    [record] = read(noun_kinds(Path, language="nl"))
    assert (record.segments[0].text, answers(record, "kind")) == ("hond", ["animal"])


def solutions(name: str) -> Rows:
    """Eight problems in two languages with enough programs, and one language with too few."""
    assert name == "rosetta_code"
    many = [
        {"task_url": f"problem {number % 8}", "language_name": language, "code": f"{language} = {number}\n\xa0\n# é: x"}
        for language in ("Python", "C")
        for number in range(ENOUGH)
    ]
    return [*many, {"task_url": "problem 1", "language_name": "Rare", "code": "?"}]


@pytest.mark.spec("PROGRAMS-1", "PROGRAMS-5")
def test_the_language_of_a_program(tmp_path: Path) -> None:
    """The rare one is not used."""
    dataset = programs(files(tmp_path, table, solutions), language="en").read(PLAN)
    assert dataset.values("programming_language") == ("C", "Python")
    assert "\xa0" not in dataset.characters
    problems = [{name for one in records for name in one.belongs_with} for records in dataset.splits.values()]
    assert sum(map(len, problems)) == len(set().union(*problems)) == 8


@pytest.mark.spec("PROGRAMS-2")
def test_two_programs_for_one_problem(tmp_path: Path) -> None:
    """Every program is in one pair at most, and no pair connects more than two problems."""
    records = read(program_pairs(files(tmp_path, table, solutions), language="en"))
    texts = [segment.text for record in records for segment in record.segments]
    assert len(texts) == len(set(texts))
    for record in records:
        one, other = (segment.text.partition(" =")[0] for segment in record.segments)
        assert one != other
        assert answers(record, "same_problem") == ["yes" if len(record.belongs_with) == 1 else "no"]
    together = {record.belongs_with for record in records if len(record.belongs_with) == 2}
    assert len(together) == 4
    assert len(set().union(*together)) == 8


CODE = """import os
def f(é):  # é: a comment
    for a in é: b = 'é'; c = 1
    return [
        1]
f(1)
"""


@pytest.mark.spec("PROGRAMS-3", "PROGRAMS-4")
def test_the_parts_of_a_program(tmp_path: Path) -> None:
    """A place is right after a letter that takes two bytes, and Python 2 is dropped."""
    rows = [{"task_url": "a", "language_name": "Python", "code": one} for one in (CODE, "print 1")]
    corpus = program_parts(files(tmp_path, table, lambda _: rows * ENOUGH), language="en")
    record = read(corpus)[0]
    function = CODE.partition("\n")[2].removesuffix("\nf(1)\n")
    assert stretches(record, "program_part") == [
        ("import os", "import"),
        (function, "function"),
        ("for a in é: b = 'é'; c = 1", "loop"),
        ("return [\n        1]", "return"),
        ("b = 'é'", "assignment"),
        ("c = 1", "assignment"),
        ("# é: a comment", "comment"),
    ]
    assert set(reasons(corpus)) == {"not valid in Python 3"}
