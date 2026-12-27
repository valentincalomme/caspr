# Your own data

<!-- code: tests/usage/test_data.py:imports -->
```python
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
```

From a file to examples takes four steps, and each only knows its own part:

| Step | What it knows |
|---|---|
| **Source** | How to read the file: raw records, with a field per column |
| **Adapter** | What those fields mean in this dataset |
| **Task** | What to ask, and what kind of answer it has |
| **Chain** | Which tasks go with which data |

## Read the data

These reviews are made up, and stand for whatever you have. The library also reads tables with `table_source`, and files with one JSON object per line with `lines_source`.

<!-- code: tests/usage/test_data.py:raw -->
```python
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
```

An `Adapter` says what the fields mean. `Take` copies a field as a label:

<!-- code: tests/usage/test_data.py:take -->
```python
relation = Take(key="label", into="entailment", values={"0": "entailment", "1": "neutral", "2": "contradiction"})
```

If a label has to be computed, write a function and pass it to `Derive`. Here four stars are close to three and five, and a translation says in which language it is:

<!-- code: tests/usage/test_data.py:derive -->
```python
def stars(raw: Raw) -> list[tuple[Choice, None]]:
    """The number of stars, and then the other numbers by how many steps away they are."""
    given = int(str(raw["stars"]))
    groups = [tuple(str(n) for n in range(1, 6) if abs(n - given) == steps) for steps in range(1, 5)]
    return [(Choice(str(given), then=tuple(group for group in groups if group)), None)]


def translation(raw: Raw) -> list[tuple[Text, None]]:
    """The English text, which says that it is English."""
    return [(Text(str(raw["english"]), frozenset({Token(language="english")})), None)]
```

A `Corpus` puts the source and the adapter together. `Constant` gives every record the same label, and a filter leaves records out:

<!-- code: tests/usage/test_data.py:corpus -->
```python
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
```

Reading it gives every record a split, by percentage. Records that share a text stay together, so no text is in two splits. This happens before any task sees the records, so it holds for all tasks. What can't be used is counted with its reason, and `dataset.report()` shows all counts.

<!-- code: tests/usage/test_data.py:read -->
```python
dataset = reviews.read(SplitPlan(train=60, dev=20, test=20, seed=0))

assert [len(records) for records in dataset.splits.values()] == [3, 1, 1]
assert [(drop.origin.position, drop.reason) for drop in dataset.dropped] == [
    (5, "under 5 characters"),
    (6, "empty text"),
]
```

## Records and labels

The result is a `Record`: one or more segments of text, with any number of labels. A label is about everything, about a segment, or about a stretch of one. `At(0, 11, 16)` is characters 11 to 16 of the first segment.

<!-- code: tests/usage/test_data.py:record -->
```python
record = Record(
    origin=Origin(source="made up", position=0),
    segments=(Segment(name="text", text="Anna loves Ghent"),),
    labels=(
        Label("sentiment", Choice("positive")),
        Label("entity", Choice("person"), At(0, 0, 4)),
        Label("entity", Choice("place"), At(0, 11, 16)),
    ),
)
```

There are three kinds of answers:

- **`Choice`**: one of several values. It can also say what comes second and third.
- **`Text`**: characters to write or to fill in, such as a translation.
- **`Rank`**: a number that only means before or after others.

## Ask something

A `Task` names the label that it asks for, and where. This one asks about every word, and words without a label are `none`:

<!-- code: tests/usage/test_data.py:word-task -->
```python
entities = Task(
    concept="entity",
    answer=Choice,
    asked_of="word",
    candidates=("person", "place", "none"),
    otherwise="none",
)

assert [answer for _, answer in entities.places(record)] == [Choice("person"), Choice("none"), Choice("place")]
```

An `Annotator` holds the tasks. A chain puts it together with the data, and makes examples:

<!-- code: tests/usage/test_data.py:chain -->
```python
rating = Task(concept="rating", answer=Choice, candidates=("1", "2", "3", "4", "5"))
hidden = Task(concept="hidden_word", answer=Text, asked_of="stretch")
annotator = Annotator(tasks=(rating, hidden), known=("language",), prepare=HideWord(concept="hidden_word"))

chain = Chain(name="reviews", data=dataset, annotator=annotator)
examples = chain.examples(chain.records("train"), seed="0")
```

- Every example here has two kinds of targets, on the same text: the rating, and the characters of a hidden word.
- `known` lists labels that the model is told. The language becomes a feature of the segment.

## Answers that say more

A choice with a second and third best gives more to learn from. The four stars of this review say nine things, such as "nearer to 4 than to 3" and "nearer to 5 than to 2":

<!-- code: tests/usage/test_data.py:ranked -->
```python
rating = Task(concept="rating", answer=Choice, candidates=("1", "2", "3", "4", "5"))
chain = Chain(name="reviews", data=dataset, annotator=Annotator(tasks=(rating,)))

[four] = [record for record in dataset.records() if record.segments[0].text == "Ik heb erg gelachen"]
[example] = chain.examples([four], seed="0")
assert len(list(compare(example))) == 9
```

With ranks, segments are compared with each other. The better answer has to be nearer to `quality:good` than the other one, and the worse one nearer to `quality:bad`:

<!-- code: tests/usage/test_data.py:rank -->
```python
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
```

## Data without labels

The text itself can also give the answer. A step such as `ChangeText` changes about half of the texts and adds a label that says which. Other steps hide characters or a word, remove spaces, or put segments in another order.

One text gives many such examples. `renewed` makes other ones in every round, about the same texts. The seed and the number of the round decide which, so they can be made again:

<!-- code: tests/usage/test_data.py:self-supervised -->
```python
shuffled = Task(concept="shuffled", answer=Choice, candidates=("yes", "no"), space="answer")
prepare = ChangeText(concept="shuffled", change=shuffle_words)
chain = Chain(name="shuffled", data=dataset, annotator=Annotator(tasks=(shuffled,), prepare=prepare))

renewed = chain.renewed(chain.records("train"), seed="0")
assert renewed is not None
first, second, again = renewed.in_round(1), renewed.in_round(2), renewed.in_round(1)

positions = range(len(renewed))
assert [first(position) for position in positions] != [second(position) for position in positions]
assert [first(position) for position in positions] == [again(position) for position in positions]
```

## Mistakes

A label that isn't there is found before anything is read, and so is a task whose answer the model would be told:

<!-- code: tests/usage/test_data.py:mistakes -->
```python
with pytest.raises(ValueError, match="'reviews' doesn't provide the label sentiment"):
    reviews.read(SplitPlan(train=60, dev=20, test=20, seed=0), needs=frozenset({"sentiment"}))

same_language = Task(
    concept="same_language", answer=Choice, candidates=("yes", "no"), given_away_by=frozenset({"language"})
)
with pytest.raises(ValueError, match="'same_language' would be given away by what is known: language"):
    Annotator(tasks=(same_language,), known=("language",))
```

From here on it is the same as in [training](training.md): declare features, make a vocabulary, train.

Next: [let the model write](producing.md).
