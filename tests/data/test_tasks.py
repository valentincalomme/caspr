"""Tests of finding what to ask about a record, and of turning it into examples.

The sentences and the numbers of comparisons are those of docs/inputs-and-tasks.md.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from random import Random

import pytest

from caspr.core.requests import END, Example, Rank, compare
from caspr.core.tokens import Token
from caspr.data.records import Answer, At, Choice, Label, Origin, Record, Segment, Text
from caspr.data.segments import HIDDEN, LastSegmentInput
from caspr.data.tasks import Annotator, Task, make_examples
from caspr.model.producer import AllAtOnce, InRounds, OneAtATime, Producer

ENGLISH, FRENCH = Token(language="english"), Token(language="french")
SPACES = {
    "character": tuple(" .ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"),
    "language": ("dutch", "german", "danish", "french", "english", "japanese"),
}


def record(*texts: str, labels: Sequence[Label] = (), names: Sequence[str] = ()) -> Record:
    """These texts, with a name for each."""
    segments = tuple(
        Segment(name=name, text=text) for name, text in zip(names or ["text"] * len(texts), texts, strict=True)
    )
    return Record(origin=Origin(source="made up", position=0), segments=segments, labels=tuple(labels))


ANNA = record(
    "Anna houdt van Gent",
    labels=[
        Label("language", Choice("dutch")),
        Label("sentiment", Choice("positive")),
        Label("rating", Choice("4", then=(("3", "5"), ("2",), ("1",)))),
        Label("entity", Choice("person"), At(0, 0, 4)),
        Label("entity", Choice("place"), At(0, 15, 19)),
        Label("masked", Text("Gent"), At(0, 15, 19)),
        Label("translation", Text("Anna loves Ghent", frozenset({ENGLISH}))),
        Label("translation", Text("Anna aime Gand", frozenset({FRENCH}))),
    ],
)
MEETING = record(
    "Ik ga de meeting cancellen.",
    labels=[Label("language", Choice("dutch", then=(("english",), ("german", "danish"))))],
)
ANSWERS = record(
    "Wat is de hoofdstad van België?",
    "Dat is Brussel.",
    "Dat weet ik niet.",
    names=["question", "answer", "answer"],
    labels=[Label("quality", Rank(2), At(1)), Label("quality", Rank(1), At(2))],
)
JUDGED = record(
    "What is the capital of Belgium?",
    "Brussels.",
    "Good question! The capital of Belgium is Brussels, a city with a long history.",
    "The capital is Antwerp.",
    names=["question", "answer", "answer", "answer"],
    labels=[
        *(Label("correctness", Rank(rank), At(place)) for place, rank in ((1, 2), (2, 2), (3, 1))),
        *(Label("conciseness", Rank(rank), At(place)) for place, rank in ((1, 3), (2, 1), (3, 2))),
        *(Label("usable", Choice(value), At(place)) for place, value in ((1, "yes"), (2, "yes"), (3, "no"))),
    ],
)
STORY = record(
    "Daarna viel hij in slaap.",
    "Tom kwam moe thuis.",
    "Hij at snel iets.",
    labels=[Label("order", Rank(rank), At(place)) for place, rank in enumerate((3, 1, 2))],
)

SENTIMENT = Task(concept="sentiment", answer=Choice, candidates=("negative", "neutral", "positive"))
RATING = Task(concept="rating", answer=Choice, candidates=("1", "2", "3", "4", "5"))
ENTITY = Task(
    concept="entity", answer=Choice, asked_of="word", candidates=("person", "place", "none"), otherwise="none"
)
MASKED = Task(concept="masked", answer=Text, asked_of="stretch")
TRANSLATION = Task(concept="translation", answer=Text, expects=frozenset({ENGLISH}))
LANGUAGE = Task(concept="language", answer=Choice)
QUALITY = Task(concept="quality", answer=Rank, asked_of="segment", candidates=("bad", "good"))
CORRECTNESS = Task(concept="correctness", answer=Rank, asked_of="segment", candidates=("wrong", "right"))
CONCISENESS = Task(concept="conciseness", answer=Rank, asked_of="segment", candidates=("wordy", "concise"))
USABLE = Task(concept="usable", answer=Choice, asked_of="segment", candidates=("yes", "no"))
ORDER = Task(concept="order", answer=Rank, asked_of="segment", candidates=("start", "end"))


def ask(
    about: Record,
    *tasks: Task,
    known: tuple[str, ...] = (),
    spaces: Mapping[str, tuple[str, ...]] = SPACES,
    producer: Producer = OneAtATime(),  # noqa: B008, it never changes
) -> list[Example]:
    """The examples of one record."""
    return make_examples(Annotator(tasks=tasks, known=known, producer=producer), [about], spaces=spaces, seed="0")


def shown(example: Example, segment: int = 0) -> str:
    """What the model reads of a segment, with an underscore for a placeholder."""
    placed = [one for one in example.input.tokens if one.token.key in {"character", "placeholder"}]
    return "".join("_" if one.token == HIDDEN else one.token.value for one in placed if one.segment == segment)


def asked(example: Example) -> list[tuple[str, int | None, int, int, str]]:
    """Every target on one line: the task, where it is asked, and the right answer."""
    return [
        (
            one.task.token.value,
            one.task.segment,
            one.task.start,
            one.task.end,
            str(one.right.value) if isinstance(one.right, Rank) else one.right.answer.value,
        )
        for one in example.targets
    ]


@pytest.mark.spec("TASKS-12")
@pytest.mark.parametrize(
    ("task", "about", "count"),
    [
        (SENTIMENT, ANNA, 2),
        (RATING, ANNA, 9),
        (ENTITY, ANNA, 8),
        (MASKED, ANNA, 212),
        (TRANSLATION, ANNA, 918),
        (LANGUAGE, MEETING, 13),
        (QUALITY, ANSWERS, 2),
        (CORRECTNESS, JUDGED, 4),
        (ORDER, STORY, 6),
    ],
    ids=lambda one: one.concept if isinstance(one, Task) else "",
)
def test_every_kind_of_answer_becomes_comparisons(task: Task, about: Record, count: int) -> None:
    """As many as in the design."""
    assert sum(len(list(compare(example))) for example in ask(about, task)) == count


@pytest.mark.spec("TASKS-4")
def test_a_task_is_asked_where_it_says() -> None:
    """Of the whole input, of every segment with a label, of every word, or only where a label is."""
    [sentiment], [entity], [usable] = ask(ANNA, SENTIMENT), ask(ANNA, ENTITY), ask(JUDGED, USABLE)
    assert asked(sentiment) == [("sentiment", None, 0, 19, "positive")]
    assert asked(entity) == [
        ("entity", 0, 0, 4, "person"),
        ("entity", 0, 5, 10, "none"),
        ("entity", 0, 11, 14, "none"),
        ("entity", 0, 15, 19, "place"),
    ]
    assert asked(usable) == [("usable", 1, 0, 9, "yes"), ("usable", 2, 0, 78, "yes"), ("usable", 3, 0, 23, "no")]
    [only_labels] = ask(ANNA, replace(ENTITY, asked_of="stretch", otherwise=None))
    assert asked(only_labels) == [("entity", 0, 0, 4, "person"), ("entity", 0, 15, 19, "place")]
    assert ask(record("no labels at all"), SENTIMENT) == []


@pytest.mark.spec("TASKS-4")
def test_a_word_in_a_longer_label_has_that_label() -> None:
    """New York is one place of two words."""
    city = record("in New York", labels=[Label("entity", Choice("place"), At(0, 3, 11))])
    [example] = ask(city, ENTITY)
    assert [answer for *_, answer in asked(example)] == ["none", "place", "place"]


@pytest.mark.spec("TASKS-13")
def test_tasks_that_are_asked_together_share_one_example() -> None:
    """The input is read once, and every task has its own targets and candidates."""
    [example] = ask(JUDGED, CORRECTNESS, CONCISENESS, USABLE)
    assert len(example.targets) == 9
    assert [str(token) for token in example.targets[0].candidates] == ["correctness:wrong", "correctness:right"]
    assert len(list(compare(example))) == 4 + 6 + 3
    # A text that has to be written is an example by itself
    assert [len(one.targets) for one in ask(ANNA, SENTIMENT, TRANSLATION)] == [1, len("Anna loves Ghent") + 1]


@pytest.mark.spec("TASKS-13")
def test_absolute_and_relative_labels_share_their_candidates() -> None:
    """Both texts are positive, and the second one more so."""
    labels: list[tuple[Answer, int]] = [
        (Choice("positive"), 0),
        (Choice("positive"), 1),
        (Rank(1), 0),
        (Rank(2), 1),
    ]
    thanks = record(
        "Good, thanks.", "Fantastic!", labels=[Label("sentiment", answer, At(place)) for answer, place in labels]
    )
    more = Task(concept="sentiment", answer=Rank, asked_of="segment", candidates=("negative", "positive"))
    [example] = ask(thanks, replace(SENTIMENT, asked_of="segment"), more)
    assert [answer for *_, answer in asked(example)] == ["positive", "positive", "1", "2"]
    assert len(list(compare(example))) == 2 + 2 + 2


@pytest.mark.spec("TASKS-8")
def test_a_hidden_text_is_asked_for_character_by_character() -> None:
    """All of it is hidden together. The positions stay, and the placeholders say nothing."""
    [example] = ask(ANNA, MASKED, known=("language",))
    assert shown(example) == "Anna houdt van ____"
    assert asked(example) == [("masked", 0, 15 + n, 16 + n, letter) for n, letter in enumerate("Gent")]
    assert not {"G", "t"} & {one.token.value for one in example.input.tokens if one.start >= 15}


@pytest.mark.spec("TASKS-17", "REQUEST-11", "REQUEST-12")
def test_a_text_to_write_is_one_example() -> None:
    """Every character is asked for on a segment after the text, and so is the end. The text itself stays as it is."""
    pair = record("cat", labels=[Label("plural", Text("cats"))])
    [example] = ask(pair, Task(concept="plural", answer=Text))
    assert shown(example) == "cat"
    assert example.input.segment_lengths == (3,)
    assert asked(example) == [("plural", 1, n, n + 1, right) for n, right in enumerate([*"cats", "end"])]
    written = ["".join(one.token.value for one in target.written) for target in example.targets]
    assert written == ["", "c", "ca", "cat", "cats"]
    assert {one.segment for target in example.targets for one in target.written} == {1}


@pytest.mark.spec("TASKS-17")
def test_a_producer_decides_what_is_asked() -> None:
    """Places after the end are the end too. An annotator without one can't make examples."""
    pair, plural = record("cat", labels=[Label("plural", Text("cats"))]), Task(concept="plural", answer=Text)
    [example] = ask(pair, plural, producer=AllAtOnce(spare=1))
    assert [answer.value for answer in example.answers()] == [*"cats", "end", "end"]
    assert not any(target.written for target in example.targets)
    [example] = ask(pair, plural, producer=InRounds(spare=1))
    places = {target.task.start for target in example.targets}
    seen = {one.start: one.token for one in example.targets[0].written}
    assert places | seen.keys() == set(range(6))
    assert all(token == (Token(character="cats"[place]) if place < 4 else END) for place, token in seen.items())
    with pytest.raises(ValueError, match="'plural' writes a text, so the annotator needs a producer"):
        Annotator(tasks=(plural,))
    assert Annotator(tasks=(plural,), producer=InRounds()).varies
    assert not Annotator(tasks=(plural,), producer=OneAtATime()).varies


@pytest.mark.spec("TASKS-14")
def test_what_an_answer_has_to_be_like() -> None:
    """The same sentence serves two tasks, and the task token says which language is asked for."""
    french = replace(TRANSLATION, expects=frozenset({FRENCH}))
    for task, expected in ((TRANSLATION, "Anna loves Ghent"), (french, "Anna aime Gand")):
        *letters, end = [answer for example in ask(ANNA, task) for answer in example.answers()]
        assert "".join(token.value for token in letters) == expected
        assert end == END
    [(feature, _)] = french.token.features
    assert (str(feature.role), feature.token) == ("role:expects", FRENCH)


@pytest.mark.spec("TASKS-15")
def test_what_is_known_is_told_on_the_segments() -> None:
    """A label about everything holds for every segment, and one about a segment only there."""
    both = record(
        "Anna houdt van Gent",
        "Anna loves Ghent",
        labels=[
            Label("topic", Choice("love")),
            Label("language", Choice("dutch"), At(0)),
            Label("language", Choice("english"), At(1)),
            Label("same_meaning", Choice("yes")),
        ],
    )
    same = Task(concept="same_meaning", answer=Choice, candidates=("yes", "no"))
    [example] = ask(both, same, known=("topic", "language"))
    told = [[str(feature.token) for feature, _ in one.token.features] for one in example.input.tokens[-2:]]
    assert told == [["topic:love", "language:dutch"], ["topic:love", "language:english"]]


@pytest.mark.spec("TASKS-15")
def test_the_answer_can_not_be_known() -> None:
    """Neither the answer itself, nor what gives it away."""
    same_language = Task(
        concept="same_language", answer=Choice, candidates=("yes", "no"), given_away_by=frozenset({"language"})
    )
    for task, known in ((same_language, "language"), (LANGUAGE, "language")):
        with pytest.raises(ValueError, match=f"'{task.concept}' would be given away by what is known: language"):
            Annotator(tasks=(task,), known=(known,))


@pytest.mark.spec("TASKS-16")
def test_candidates_are_listed_or_known() -> None:
    """Without a list, they are all values that the data has. A listed task refuses a label that isn't on it."""
    [example] = ask(ANNA, LANGUAGE)
    assert {token.value for token in example.targets[0].candidates} == set(SPACES["language"])
    [example] = ask(ANNA, replace(ENTITY, candidates=()), spaces={"entity": ("person", "place")})
    assert [token.value for token in example.targets[0].candidates] == ["person", "place", "none"]
    mistake = record("text", labels=[Label("sentiment", Choice("postive"))])
    with pytest.raises(ValueError, match="'sentiment:postive' is not one of the candidates"):
        ask(mistake, SENTIMENT)


@pytest.mark.spec("TASKS-16")
def test_the_key_of_the_candidates_can_be_another_one() -> None:
    """All tasks with a yes or a no share the same two tokens."""
    [example] = ask(JUDGED, replace(USABLE, space="answer"))
    assert [str(token) for token in example.targets[0].candidates] == ["answer:yes", "answer:no"]


def test_ranks_that_are_all_the_same_ask_nothing() -> None:
    """There is no comparison to learn from."""
    tie = record("a", "b", labels=[Label("quality", Rank(1), At(0)), Label("quality", Rank(1), At(1))])
    assert ask(tie, QUALITY) == []


def test_only_the_last_segment_can_be_shown() -> None:
    """As a control, for a task about the whole input."""
    pair = record("a dog runs", "no dog runs", labels=[Label("inference", Choice("no"))])
    task = Task(concept="inference", answer=Choice, candidates=("yes", "no"))
    annotator = Annotator(tasks=(task,), build=LastSegmentInput())
    [example] = annotator.annotate(pair, [], spaces=SPACES, rng=Random(0))  # noqa: S311, not about secrets
    assert shown(example) == "no dog runs"
    assert asked(example) == [("inference", None, 0, 11, "no")]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"answer": Rank}, "a rank needs a low and a high end"),
        ({"answer": Rank, "candidates": ("bad", "good")}, "a rank compares places"),
        ({"candidates": ("one",)}, "one candidate leaves nothing to choose"),
        ({"answer": Text, "otherwise": "none"}, "only a choice can have an answer where there is no label"),
        ({"expects": frozenset({ENGLISH})}, "only a text can have properties"),
        ({"answer": Text, "asked_of": "word"}, "a text is written for the whole input, or found in a stretch"),
        ({"candidates": ("a", "b"), "otherwise": "c"}, "'c' is not a candidate"),
    ],
)
def test_a_task_that_contradicts_itself_is_refused(change: dict[str, object], problem: str) -> None:
    """When it is written, and not when it is used."""
    with pytest.raises(ValueError, match=f"the task 'topic': {problem}"):
        replace(Task(concept="topic", answer=Choice), **change)  # type: ignore[arg-type]


def test_an_annotator_asks_something() -> None:
    """Otherwise there are no examples."""
    with pytest.raises(ValueError, match="at least one task"):
        Annotator(tasks=())
