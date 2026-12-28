# Templates and placeholders

<!-- code: tests/usage/test_templates.py:imports -->
```python
from caspr.core.tokens import Token
from caspr.data.features import Declare, DeclaredFeatures
from caspr.data.placeholders import (
    Replaced,
    Substitute,
    Typed,
    Words,
    placeholders,
    stretches,
    template,
)
from caspr.data.records import At, Choice, Label, Origin, Record, Segment
from caspr.data.segments import SPAN
from caspr.data.tasks import Annotator, RenewedExamples, Task, make_examples
from caspr.data.words import WordSpans
from caspr.experiments.first_prediction import learn_by_heart
```

A sentence can have a placeholder where a word would be. In a template, its features stand between brackets:

<!-- code: tests/usage/test_templates.py:templates -->
```python
MADE_UP = Origin(source="made up", position=0)
ENGLISH = Label("language", Choice("english"))
TEMPLATES = [
    Record(
        origin=MADE_UP,
        segments=(template(text, name="sentence"),),
        labels=(Label("alive", Choice(answer)), ENGLISH),
    )
    for text, answer in (
        ("the [means concept:animal] waits", "yes"),
        ("the [means concept:vehicle] waits", "no"),
    )
]
```

"the [means concept:animal] waits" is one example that stands for many sentences: any animal can wait. For the model, the placeholder is one token without characters. It is the same token as that of any word, `segment:word`, with features that say what stands there:

<!-- code: tests/usage/test_templates.py:placeholder -->
```python
sentence = template("the [means concept:animal] waits", name="sentence")
[animal] = sentence.placeholders
assert str(animal.token) == "segment:word"
assert [str(feature.token) for feature, _ in animal.token.features] == ["concept:animal"]
```

## Lengths and words

A placeholder needs a length, so that the words around it are as far apart as in a real sentence. `Words` says which words it stands for, and each time a random one of them gives the length:

<!-- code: tests/usage/test_templates.py:words -->
```python
ANIMAL = SPAN.feature("means", concept="animal")
VEHICLE = SPAN.feature("means", concept="vehicle")
WORDS = Words({ANIMAL: ["dog", "horse", "elephant"], VEHICLE: ["car", "truck", "bicycle"]})
```

The same words can also fill in a template. A placeholder that occurs twice in a record gets the same word both times.

<!-- code: tests/usage/test_templates.py:fill -->
```python
fill = Substitute(find=placeholders, put=Replaced(words=WORDS), share=1)
rng = random.Random(0)
filled = [fill(TEMPLATES[0], (), rng=rng).segments[0].text for _ in range(20)]
assert set(filled) == {"the dog waits", "the horse waits", "the elephant waits"}
```

## Learn from templates

Here the model learns from the two templates only, with new lengths in every round. It never sees a horse or a truck. All it gets is a feature that says what the word means:

<!-- code: tests/usage/test_templates.py:learn -->
```python
lengths = Substitute(find=placeholders, put=Typed(words=WORDS), share=1)
alive = Task(concept="alive", answer=Choice, candidates=("yes", "no"), space="answer")
spaces = {"alive": ("yes", "no")}
known = DeclaredFeatures(
    {
        Token(english="horse"): {"means": "concept:animal"},
        Token(english="truck"): {"means": "concept:vehicle"},
    }
)
declare = Declare(levels=1, words=WordSpans(known=known))

learning = Annotator(tasks=(alive,), known=("language",), prepare=lengths)
renewed = RenewedExamples(learning, TEMPLATES, spaces=spaces, seed="0")
rounds = [renewed.in_round(number) for number in range(5)]
examples = [declare.example(example(position)) for example in rounds for position in range(2)]
predictor, _ = learn_by_heart(examples, seed=0, rounds=100)
```

Then it gets real sentences:

<!-- code: tests/usage/test_templates.py:real -->
```python
def real(text: str) -> str:
    record = Record(
        origin=MADE_UP,
        segments=(Segment(name="sentence", text=text),),
        labels=(Label("alive", Choice("yes")), ENGLISH),
    )
    annotator = Annotator(tasks=(alive,), known=("language",))
    [example] = make_examples(annotator, [record], spaces=spaces, seed="0")
    return predictor.predict(declare.example(example).requests()[0]).answer.value

assert real("the horse waits") == "yes"
assert real("the truck waits") == "no"
```

The template and the word say the same thing, `means concept:animal`, so what the model learned from one holds for the other. Without that feature, the model has no reason to treat "horse" like the placeholder.

## Take words out of a text

The other way around, words can make place for placeholders. Labels say which ones:

<!-- code: tests/usage/test_templates.py:redact -->
```python
call = Record(
    origin=MADE_UP,
    segments=(Segment(name="request", text="call mary on friday"),),
    labels=(
        Label("slot", Choice("person"), At(0, 5, 9)),
        Label("slot", Choice("date"), At(0, 13, 19)),
    ),
)
lengths = Words.labeled([call], "slot")
redact = Substitute(find=stretches("slot"), put=Typed(words=lengths), share=1)
[request] = redact(call, (), rng=random.Random(0)).segments
assert request.text == "call      on       "
assert [one.token.features[0].feature.token.value for one in request.placeholders] == ["person", "date"]
```

In an experiment, that is one line of a task about a label: `redact = { kind = "typed", concept = "slot", share = 1.0 }`.

| Kind | What takes the place of "mary" |
|---|---|
| `typed` | A placeholder that says `slot:person` |
| `generic` | A placeholder that says nothing |
| `removed` | Nothing. One of the two spaces around it goes as well |
| `replaced` | Another person from the training data |

- **Only training texts are changed.** Development and test are always real text.
- **`share`** is the chance that a word is replaced. Every round draws again.
- **A type that is the answer is hidden.** If the task asks for `slot`, a typed placeholder says nothing, and its length can be that of any slot.

> **This is not about privacy**
>
> What is left of a text can still say who it is about, and so can a type.
