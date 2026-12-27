"""From raw records to examples. Shown in tutorial/data.md."""

# --8<-- [start:imports]
import pytest

from caspr.core.requests import Rank, compare
from caspr.core.tokens import Token
from caspr.data.adapters import Adapter, Constant, Corpus, Derive, Length, Take, TakeSegment
from caspr.data.chains import Chain
from caspr.data.prepare import ChangeText, HideWord, shuffle_words
from caspr.data.records import At, Choice, Label, Origin, Record, Segment, Text
from caspr.data.sources import ListSource, Raw
from caspr.data.splits import SplitPlan
from caspr.data.tasks import Annotator, Task

# --8<-- [end:imports]

# --8<-- [start:raw]
REVIEWS = ListSource[Raw](
    [
        {"text": "What a lovely film", "stars": 5, "english": "What a lovely film"},
        {"text": "Mooie muziek, zwak verhaal", "stars": 3, "english": "Nice music, weak story"},
        {"text": "Slechte film", "stars": 1, "english": "Bad film"},
        {"text": "Ik heb erg gelachen", "stars": 4, "english": "I laughed a lot"},
        {"text": "Veel te lang en saai", "stars": 2, "english": "Far too long and dull"},
        {"text": "Ok", "stars": 3, "english": "Ok"},
        {"text": "", "stars": 4, "english": "Great"},
    ]
)
# --8<-- [end:raw]


# --8<-- [start:derive]
def stars(raw: Raw) -> list[tuple[Choice, None]]:
    """The number of stars, and then the other numbers by how many steps away they are."""
    given = int(str(raw["stars"]))
    groups = [tuple(str(n) for n in range(1, 6) if abs(n - given) == steps) for steps in range(1, 5)]
    return [(Choice(str(given), then=tuple(group for group in groups if group)), None)]


def translation(raw: Raw) -> list[tuple[Text, None]]:
    """The English text, which says that it is English."""
    return [(Text(str(raw["english"]), frozenset({Token(language="english")})), None)]


# --8<-- [end:derive]

# --8<-- [start:corpus]
reviews = Corpus(
    name="reviews",
    open=lambda: REVIEWS,
    adapter=Adapter(
        segments=(TakeSegment(key="text", into="review"),),
        labels=(
            Constant(into="language", answer=Choice("dutch")),
            Derive(into="rating", function=stars),
            Derive(into="translation", function=translation),
        ),
    ),
    filters=(Length(at_least=5),),
)
# --8<-- [end:corpus]


def test_read_a_dataset() -> None:
    """Every record gets a split, and what can't be used is counted."""
    # --8<-- [start:read]
    dataset = reviews.read(SplitPlan(train=60, dev=20, test=20, seed=0))

    assert [len(records) for records in dataset.splits.values()] == [3, 1, 1]
    assert [(drop.origin.position, drop.reason) for drop in dataset.dropped] == [
        (5, "under 5 characters"),
        (6, "empty text"),
    ]
    # --8<-- [end:read]


def test_a_record_holds_any_label() -> None:
    """About all of it, or about a place in it."""
    # --8<-- [start:record]
    record = Record(
        origin=Origin(source="made up", position=0),
        segments=(Segment(name="text", text="Anna loves Ghent"),),
        labels=(
            Label("sentiment", Choice("positive")),
            Label("entity", Choice("person"), At(0, 0, 4)),
            Label("entity", Choice("place"), At(0, 11, 16)),
        ),
    )
    # --8<-- [end:record]
    # --8<-- [start:word-task]
    entities = Task(
        concept="entity",
        answer=Choice,
        asked_of="word",
        candidates=("person", "place", "none"),
        otherwise="none",
    )

    assert [answer for _, answer in entities.places(record)] == [Choice("person"), Choice("none"), Choice("place")]
    # --8<-- [end:word-task]


def test_ask_two_tasks_at_once() -> None:
    """One example, with a target for each."""
    dataset = reviews.read(SplitPlan(train=60, dev=20, test=20, seed=0))
    # --8<-- [start:chain]
    rating = Task(concept="rating", answer=Choice, candidates=("1", "2", "3", "4", "5"))
    hidden = Task(concept="hidden_word", answer=Text, asked_of="stretch")
    annotator = Annotator(tasks=(rating, hidden), known=("language",), prepare=HideWord(concept="hidden_word"))

    chain = Chain(name="reviews", data=dataset, annotator=annotator)
    examples = chain.examples(chain.records("train"), seed="0")
    # --8<-- [end:chain]
    assert len(examples) == 3
    for example in examples:
        assert str(example.targets[0].task.token) == "task:rating"
        assert {str(target.task.token) for target in example.targets[1:]} == {"task:hidden_word"}


def test_a_ranked_answer_says_more() -> None:
    """Four stars are one step from three and five, two from two, and three from one."""
    dataset = reviews.read(SplitPlan(train=60, dev=20, test=20, seed=0))
    # --8<-- [start:ranked]
    rating = Task(concept="rating", answer=Choice, candidates=("1", "2", "3", "4", "5"))
    chain = Chain(name="reviews", data=dataset, annotator=Annotator(tasks=(rating,)))

    [four] = [record for record in dataset.records() if record.segments[0].text == "Ik heb erg gelachen"]
    [example] = chain.examples([four], seed="0")
    assert len(list(compare(example))) == 9
    # --8<-- [end:ranked]


def test_rank_answers() -> None:
    """The segments are compared with each other."""
    # --8<-- [start:rank]
    judged = Record(
        origin=Origin(source="made up", position=0),
        segments=(
            Segment(name="question", text="What is the capital of Belgium?"),
            Segment(name="answer", text="Brussels."),
            Segment(name="answer", text="I don't know."),
        ),
        labels=(Label("quality", Rank(2), At(1)), Label("quality", Rank(1), At(2))),
    )
    quality = Task(concept="quality", answer=Rank, asked_of="segment", candidates=("bad", "good"))
    # --8<-- [end:rank]
    assert quality.places(judged) == [(At(1), Rank(2)), (At(2), Rank(1))]


def test_no_labels_are_needed() -> None:
    """The text itself gives the answer, with other examples in every round."""
    dataset = reviews.read(SplitPlan(train=60, dev=20, test=20, seed=0))
    # --8<-- [start:self-supervised]
    shuffled = Task(concept="shuffled", answer=Choice, candidates=("yes", "no"), space="answer")
    prepare = ChangeText(concept="shuffled", change=shuffle_words)
    chain = Chain(name="shuffled", data=dataset, annotator=Annotator(tasks=(shuffled,), prepare=prepare))

    renewed = chain.renewed(chain.records("train"), seed="0")
    assert renewed is not None
    first, second, again = renewed.in_round(1), renewed.in_round(2), renewed.in_round(1)

    positions = range(len(renewed))
    assert [first(position) for position in positions] != [second(position) for position in positions]
    assert [first(position) for position in positions] == [again(position) for position in positions]
    # --8<-- [end:self-supervised]


def test_mistakes_are_found_early() -> None:
    """Before anything is trained, and where possible before anything is read."""
    # --8<-- [start:mistakes]
    with pytest.raises(ValueError, match="'reviews' doesn't provide the label sentiment"):
        reviews.read(SplitPlan(train=60, dev=20, test=20, seed=0), needs=frozenset({"sentiment"}))

    same_language = Task(
        concept="same_language", answer=Choice, candidates=("yes", "no"), given_away_by=frozenset({"language"})
    )
    with pytest.raises(ValueError, match="'same_language' would be given away by what is known: language"):
        Annotator(tasks=(same_language,), known=("language",))
    # --8<-- [end:mistakes]


def test_take_copies_a_field() -> None:
    """The simplest label. What the dataset calls it is translated."""
    # --8<-- [start:take]
    relation = Take(key="label", into="entailment", values={"0": "entailment", "1": "neutral", "2": "contradiction"})
    # --8<-- [end:take]
    assert list(relation.labels({"label": 2})) == [Label("entailment", Choice("contradiction"))]
