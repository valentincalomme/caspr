<!-- Copy of a document by Valentin. Change the repository's own documents, not this copy. -->

> **What this is.** A copy, made on 27 December 2026, of Valentin's document ["CASPr: inputs, tasks and data pipeline"](https://claude.ai/artifact/Jj6LquK7DXbJftHbPFrS9V) of 26 December. The diagrams are only there. Here they are plain text.
>
> **It is a design, not the library.** The classes below are not those in `src/caspr`. The Python in it was run on 27 December and gives the output it shows.
>
> **It is not the last word everywhere.** Where it differs from what was settled before, the choice is open: `docs/status.md`. What it changes is written into `docs/research.md` (3.2, 3.3, 3.6) and `docs/implementation.md` (section 3).

# CASPr: inputs, tasks and data pipeline

Dec 26, 2026 · @Valentin Calomme

CASPr is a character-level language model that learns many tasks and languages at once. This document describes what it can be given and asked (sections 1 to 6), how datasets are turned into training examples (sections 7 to 14), and what is decided and still open (sections 15 to 17).

## 1. Tasks as distances

A task projects a text, or a piece of it, onto a space: the language space, the sentiment space, the part-of-speech space. The space holds tokens, such as `sentiment:positive`, and the answer is read from the distances to them.

*Diagram: One text, projected onto three spaces (Illustration: distances are not to scale)*

a token of the space · where the text lands\
Anna houdt van Gent\
sentiment · negative · neutral · positive\
language · dutch · german · english · finnish\
rating · 1 · 2 · 3 · 4 · 5

Every label can then be written as a statement of one form:

> Once projected onto space A, the text must be closer to X than to Y.

This covers more than picking the right answer:

| Statement | Used for |
| --- | --- |
| closest to X | classification, tagging |
| closest to X, and closer to Y than to Z | ordered or related answers, such as star ratings |
| this text is closer to X than that text is | comparisons, such as “this answer is better than that one” |
| each character is closest to the right character | generation, as a series of small classifications |

The tokens are not fixed outputs of the model. They live in the same space as everything else, so an answer can be added or described by its features, and two related answers can lie close together.

### Two kinds of relative labels

A label can do more than name the right answer. It can also say what comes close, in two directions:

*Diagram: A label can rank answers for a text, or texts for an answer (Illustration: distances are not to scale)*

a text · an answer\
Rank answers · for one text · Ik ga de meeting cancellen. · dutch · english · german, danish · the rest\
Rank texts · for one answer · correct · The capital is Brussels. · The capital is Antwerp.\
farther away

|  | Rank answers for one text | Rank texts for one answer |
| --- | --- | --- |
| Says | which other answers come close | which text comes closer |
| Example | “Ik ga de meeting cancellen.” is Dutch, and then closest to English | “Brussels.” is more correct than “Antwerp.” |
| Can come from | votes of several people, scores of another model, a rule | a person or model that compared two texts |
| In code | `Choice` with `then` | `Rank` |

### Why this suits judging language models

Judging the output of a language model is mostly a relative question. Which of these four drafts is best? Does the new prompt give better answers than the old one? A score from 1 to 10 is hard to give and differs from person to person. Choosing the better of two is often easier.

CASPr can express such judgements directly:

- **A criterion is a task.** Correctness, tone or conciseness each need a name and two tokens for their ends. The model itself does not change.
- **Absolute and relative labels share one space.** “Both answers are usable” and “the first one is better” can be learned together.
- **Several criteria are answered in one reading.** The answers are read once, and each criterion is another projection.
- **The same model does the surrounding work,** such as checking the language, the topic or the entities in an answer.

Learning from comparisons is not new. Reward models are trained this way, and small ones exist: [TinyRM](https://icml.cc/virtual/2025/51863) reports that models from 400 million parameters rival far larger ones on reasoning and safety. The case for CASPr is therefore not that it is small, but that one model and one loss cover all these kinds of labels. That still has to be shown.

The data exists. [HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) has over 40,000 human comparisons of answers, and lists Dutch among its languages. [HelpSteer](https://arxiv.org/pdf/2311.09528) rates 37,000 English answers on several criteria, including correctness and verbosity.

## 2. Inputs

The code blocks in this document form one small, complete implementation. They run in order on Python 3.12 or later, using only the standard library.

```python
import hashlib
import random
import re
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, permutations, product
from typing import Literal, Protocol, runtime_checkable
```

### Segments

An input is a list of segments. Most inputs hold one. A task about two texts, such as a premise and a hypothesis, holds two.

```python
@dataclass(frozen=True)
class Segment:
    name: str    # what this segment is, such as "premise"
    text: str
```

Each segment is a separate text with its own positions, starting at 0. If segments were joined into one text, the last character of one and the first of the next would look like neighbours, and every position in the second would depend on the length of the first.

Segments form a flat list, not a tree. Structure inside a segment does not need to be stored, because any stretch of text can be pointed at directly.

### Places

A place is a segment, and optionally a start and an end within it.

```python
@dataclass(frozen=True)
class At:
    segment: int
    start: int | None = None    # None means the whole segment
    end: int | None = None
```

| Place | Written as |
| --- | --- |
| the whole input | `None` |
| one segment | `At(1)` |
| a stretch of a segment | `At(1, 10, 14)` |

The segment number says which segment, not which comes first. Segments are unordered unless a task needs otherwise.

### Tokens and features

Everything that carries meaning is a token: a key and a value, such as `language:dutch`. A feature links one token to another, with a role that names the relation.

```python
@dataclass(frozen=True)
class Token:
    key: str
    value: str
    features: tuple["Feature | tuple[Feature, float]", ...] = ()

    def __post_init__(self) -> None:
        pairs = tuple(item if isinstance(item, tuple) else (item, 1.0) for item in self.features)
        if any(weight <= 0 for _, weight in pairs):
            raise ValueError(f"{self}: a weight must be above 0")
        object.__setattr__(self, "features", pairs)    # always stored as pairs

    def __str__(self) -> str:
        return f"{self.key}:{self.value}"


@dataclass(frozen=True)
class Feature:
    token: Token
    role: str = "has"
    polarity: float = 1.0    # from -1 (has not) to 1 (has)
```

Polarity is part of a feature, because it changes what the feature says. A weight is not. It only means something next to the other features of the same token, so it is passed beside the feature:

```python
german, english = Token("language", "german"), Token("language", "english")
dutch = Token("language", "dutch", features=(
    Feature(Token("script", "latin")),              # the same as weight 1.0
    (Feature(german, role="similar_to"), 0.8),
    (Feature(english, role="similar_to"), 0.5),
))
for feature, weight in dutch.features:
    print(feature.role, feature.token, weight)
```

```text
has script:latin 1.0
similar_to language:german 0.8
similar_to language:english 0.5
```

## 3. Labels

Everything known about an input is a label. That includes its language, which is not a property of the text itself. A label has a concept, an answer, and the place it is about.

There are four kinds of answers:

| Answer | What it is | Examples |
| --- | --- | --- |
| `Choice` | one answer from a space, and optionally the ones that come next | sentiment, entity type, language, star rating |
| `Text` | characters to be written | translation, masked text |
| `At` | another place in the input | the head of a word, the answer to a question in a document |
| `Rank` | a number that only means “before” or “after” others | order of segments, which answer is better |

```python
@dataclass(frozen=True)
class Choice:
    value: str
    then: tuple[tuple[str, ...], ...] = ()    # the next closest answers, nearest first


@dataclass(frozen=True)
class Text:
    value: str
    properties: tuple[Token, ...] = ()        # what this text is like, such as its language


@dataclass(frozen=True)
class Rank:
    value: int


type Answer = Choice | Text | At | Rank


@dataclass(frozen=True)
class Label:
    concept: str
    answer: Answer
    at: At | None = None    # None means the whole input
```

The kind of answer and the place are independent. Together they tell tasks apart that look alike: classification and translation are both about the whole input, but one is a choice and the other is text.

|  | Choice | Text | Place | Rank |
| --- | --- | --- | --- | --- |
| **Whole input** | sentiment, inference, same meaning | translation | question answering |  |
| **One segment** | language of that segment |  | which segment comes next | order, quality |
| **A stretch** | entities, part of speech, relation type | masked text | head of a word |  |

An empty cell is a combination without an example yet, not one that is impossible.

### Records

A record is an input with everything that is known about it. It has no field for any particular task, so a new kind of label never changes it.

```python
@dataclass(frozen=True)
class Record:
    segments: tuple[Segment, ...]
    labels: tuple[Label, ...] = ()
```

One sentence with labels for several tasks:

```python
anna = Record(
    segments=(Segment("text", "Anna houdt van Gent"),),
    labels=(
        Label("language", Choice("dutch")),
        Label("sentiment", Choice("positive")),
        Label("rating", Choice("4", then=(("3", "5"), ("2",), ("1",)))),
        Label("entity", Choice("person"), At(0, 0, 4)),
        Label("entity", Choice("place"), At(0, 15, 19)),
        Label("masked", Text("Gent"), At(0, 15, 19)),
        Label("translation", Text("Anna loves Ghent", (Token("language", "english"),))),
        Label("translation", Text("Anna aime Gand", (Token("language", "french"),))),
    ),
)
```

A translation needs its own language on the label. The language of the input says nothing about it, and one sentence can have translations into several languages.

**A label can be an answer or a given.** The language can be what a task asks for, or a feature that helps with another task.

## 4. Tasks and examples

A record says what is known. A task says what to ask. Combining the two gives an example: what the model sees, and the targets it should reach.

*Diagram: An example holds what is asked, what is read, and what to predict (Translation as a training example)*

Task · what is asked · concept:translation · expects language:english, choose from all characters\
Segments · what is read · segment 0 · 0 · 19 · Anna houdt van Gent · segment:text · has language:dutch\
Targets · what to predict · end · one character at each position, then the end · A · n · n · a · l · o · v · e · s · G · h · e · n · t

### Task

A task is a description, not a class to write. Its concept names the space, and is also the name of the label that holds the answer.

```python
@dataclass(frozen=True, kw_only=True)
class Task:
    concept: str
    answer: type                               # Choice, Text, At or Rank
    asked_of: Literal["input", "segment", "word", "stretch"] = "input"
    candidates: tuple[str, ...] = ()           # empty: every known value of the concept
    otherwise: str | None = None               # the choice where there is no label
    expects: tuple[Token, ...] = ()            # required properties of the answer
    given_away_by: tuple[str, ...] = ()        # labels that would reveal the answer

    def __post_init__(self) -> None:
        if self.answer is Choice and len(self.candidates) == 1:
            raise ValueError(f"{self.concept}: one candidate leaves nothing to choose")
        if self.answer is Rank and len(self.candidates) != 2:
            raise ValueError(f"{self.concept}: a rank needs a low and a high end")
```

Most tasks need two or three fields. The others have a default and are only set when a task needs them:

```python
simple = Task(
    concept="sentiment",
    answer=Choice,
    candidates=("negative", "neutral", "positive"),
)
guarded = Task(
    concept="same_language",       # are both segments in the same language?
    answer=Choice,
    candidates=("yes", "no"),
    given_away_by=("language",),   # knowing both languages answers this
)
```

| Field | Set it when | Example |
| --- | --- | --- |
| `concept`, `answer` | always | sentiment, answered with a choice |
| `candidates` | the answer comes from a fixed set, or for a rank, to name its two ends | negative, neutral, positive |
| `asked_of` | the task is not about the whole input | `"word"` for entities |
| `otherwise` | places without a label also have an answer | `"none"` for words that are not an entity |
| `expects` | the answer must have a certain property | a translation in English |
| `given_away_by` | another label would reveal the answer | the language of each segment, for `same_language` |

**Candidates are what an answer is compared with, not the only answers that exist.** Sentiment has a fixed set, so the task lists it, and a typing mistake in a label raises an error. Languages have no fixed set, so that task leaves `candidates` empty. It then compares with every language known so far, and a new language needs no change to the task.

`given_away_by` is a safety check and does not change what the model sees. Labels can be given to the model as features, such as `language:dutch`. For most tasks that helps. For `same_language` it would be the answer: with `dutch` on one segment and `english` on the other, the model no longer has to read the text. Listing `language` here makes that combination raise an error when the pipeline is built.

`asked_of` says where the task is asked. `"word"` asks at every word, `"stretch"` only where a label is.

### Example

```python
@dataclass(frozen=True)
class Shown:
    token: Token                    # such as segment:premise, with its features
    text: str
    hidden: tuple[int, ...] = ()    # positions whose character is not shown


@dataclass(frozen=True)
class Target:
    task: Task
    at: At | None
    answer: Answer


@dataclass(frozen=True)
class Example:
    segments: tuple[Shown, ...]
    targets: tuple[Target, ...]
```

An example can hold targets of several tasks, so that tasks asked together can help each other.

### Finding the targets

The task decides at which places to ask, and the labels give the answers.

```python
def words(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in re.finditer(r"\w+|[^\w\s]", text)]


def places(asked_of: str, texts: Sequence[str]) -> list[At | None]:
    if asked_of == "input":
        return [None]
    if asked_of == "segment":
        return [At(number) for number in range(len(texts))]
    return [At(number, *span) for number, text in enumerate(texts) for span in words(text)]


def covers(label: At | None, place: At | None) -> bool:
    """Is a label at this place, or on a stretch around it?"""
    if label == place:
        return True
    if label is None or place is None or label.segment != place.segment:
        return False
    if label.start is None or place.start is None:
        return False
    return label.start <= place.start and place.end <= label.end


def find_targets(task: Task, record: Record) -> list[Target]:
    about = [label for label in record.labels if label.concept == task.concept]
    labels = [label for label in about if isinstance(label.answer, task.answer)]
    if about and not labels:
        raise ValueError(f"{task.concept}: expected a {task.answer.__name__}")
    if task.answer is Text:
        labels = [label for label in labels if set(task.expects) <= set(label.answer.properties)]
    if task.answer is Choice and task.candidates:
        for label in labels:
            named = {label.answer.value, *(value for group in label.answer.then for value in group)}
            if unknown := named - set(task.candidates):
                raise ValueError(f"{task.concept}: {sorted(unknown)} are not candidates")
    if task.asked_of == "stretch":
        return [Target(task, label.at, label.answer) for label in labels]
    targets = []
    for place in places(task.asked_of, [segment.text for segment in record.segments]):
        answer = next((label.answer for label in labels if covers(label.at, place)), None)
        if answer is None and task.otherwise is not None:
            answer = Choice(task.otherwise)
        if answer is not None:
            targets.append(Target(task, place, answer))
    return targets
```

### Building the example

Masked text is hidden where it stands, so its positions stay. A new text, such as a translation, is only a target. It is not part of what the model is given, so the segments stay as they are.

```python
def build_example(record: Record, targets: Sequence[Target], known: Sequence[str]) -> Example:
    shown = []
    for number, segment in enumerate(record.segments):
        features = tuple(
            Feature(Token(label.concept, label.answer.value))
            for label in record.labels
            if label.concept in known and label.at in (None, At(number))
        )
        shown.append(Shown(Token("segment", segment.name, features), segment.text))
    for target in targets:
        if isinstance(target.answer, Text) and target.at is not None:
            at, old = target.at, shown[target.at.segment]
            text = old.text[:at.start] + "_" * (at.end - at.start) + old.text[at.end:]
            hidden = tuple(sorted({*old.hidden, *range(at.start, at.end)}))
            shown[at.segment] = Shown(old.token, text, hidden)
    return Example(tuple(shown), tuple(targets))
```

### Annotator

The annotator puts these steps together. `known` lists the labels that are given as features, and `prepare` is an optional step that changes the record first, such as masking a word (section 11).

```python
class Prepare(Protocol):
    adds: frozenset[str]    # the labels it creates

    def __call__(self, record: Record) -> Record: ...


class Annotator:
    def __init__(self, *tasks: Task, known: Sequence[str] = (),
                 prepare: Prepare | None = None) -> None:
        for task in tasks:
            leaks = {task.concept, *task.given_away_by} & set(known)
            if leaks:
                raise ValueError(f"{sorted(leaks)} would give away {task.concept}")
        made = prepare.adds if prepare else frozenset()
        self.needs = frozenset({task.concept for task in tasks} | set(known)) - made
        self._tasks, self._known, self._prepare = tasks, known, prepare

    def annotate(self, record: Record) -> Iterable[Example]:
        if self._prepare:
            record = self._prepare(record)
        targets = [target for task in self._tasks for target in find_targets(task, record)]
        if targets:
            yield build_example(record, targets, self._known)
```

**The answer must never be in the input.** Hidden characters are removed from the text, and a label that a task asks for, or that would give it away, cannot be listed as `known`.

## 5. Every kind of task

*Diagram: One sentence, five tasks, the same structure (The five basic kinds of tasks on the same sentence)*

shown to the model\
hidden\
answer\
Classification · one label for the input · Anna houdt van Gent · sentiment:positive\
Sequence tagging · one label for each word\
Anna\
houdt\
van\
Gent\
person\
none\
none\
place\
Language modelling · fill in part of a text\
Anna houdt van\
G\
e\
n\
t\
Text generation · write a new text · Anna houdt van Gent · Anna loves Ghent\
Multiple inputs · one label for two segments · Anna houdt van Gent · Anna kent Gent · inference:entailment

| Kind of task | Segments | Asked of | Answer |
| --- | --- | --- | --- |
| Classification | one | the input | `Choice` |
| Sequence tagging | one | each word | `Choice` |
| Language modelling | one | a hidden stretch | `Text` |
| Text generation | one or more | the input | `Text` |
| Multiple inputs | two or more | the input | `Choice` |
| Ranked answers, such as ratings | one or more | the input | `Choice` that also names what comes next |
| Comparison and ordering | two or more | each segment | `Rank` |
| Linking, such as dependency parsing | one | each word | `At` and `Choice` together |

The examples below use this helper, which prints what the model sees and what it should answer.

```python
def show(annotator: Annotator, record: Record) -> None:
    for example in annotator.annotate(record):
        texts = [segment.text for segment in example.segments]
        for number, segment in enumerate(example.segments):
            print(f"{number} [{segment.token}] {segment.text}")
        for target in example.targets:
            at, answer = target.at, target.answer
            where = "input" if at is None else str(at.segment)
            if at is not None and at.start is not None:
                where += f", {at.start} to {at.end}"
            if isinstance(answer, At):
                whole = answer.start is None
                said = f"segment {answer.segment}" if whole else texts[answer.segment][answer.start:answer.end]
            else:
                said = answer.value
            print(f"  {target.task.concept} ({where}): {said}")
```

### Classification

```python
sentiment = Task(
    concept="sentiment",
    answer=Choice,
    candidates=("negative", "neutral", "positive"),
)
show(Annotator(sentiment, known=["language"]), anna)
```

```text
0 [segment:text] Anna houdt van Gent
  sentiment (input): positive
```

### Ranked answers: what else comes close

A label can name the right answer and then the ones that come next, nearest first. Answers in the same group are not compared with each other. Everything that is not named comes last.

| Text | Task | Closest | Then | Then | Then |
| --- | --- | --- | --- | --- | --- |
| Het hotel was mooi, het ontbijt iets minder. | rating | 4 | 3, 5 | 2 | 1 |
| Anna houdt van Gent | language | dutch | german, danish | french | english |
| Ik ga de meeting cancellen. | language | dutch | english | german, danish | the rest |
| Jeg bor i Oslo. | language | norwegian | danish | swedish | the rest |
| I was charged twice and now I cannot log in. | topic | billing | account | the rest |  |
| Prima, verder geen opmerkingen. | sentiment | neutral | positive | negative |  |

The ranking belongs to the label, so two Dutch sentences can have different ones. The fourth sentence is also correct Danish, which is why Danish comes second. In the last one, the ranking could come from people who voted: six for neutral, three for positive, one for negative.

**When to use it.** A ranking is worth adding when it says something about this text. If every Dutch sentence has the same ranking, it says something about Dutch itself. That fits better as a feature of the token, such as `similar_to` German, which also helps for answers never seen in training.

In code, the rating of `anna` in section 3 already has such a ranking. The task stays an ordinary choice:

```python
rating = Task(
    concept="rating",
    answer=Choice,
    candidates=("1", "2", "3", "4", "5"),
)
show(Annotator(rating, known=["language"]), anna)
```

```text
0 [segment:text] Anna houdt van Gent
  rating (input): 4
```

The language task has no fixed candidates. The label says that English comes second for this sentence:

```python
meeting = Record(
    segments=(Segment("text", "Ik ga de meeting cancellen."),),
    labels=(Label("language", Choice("dutch", then=(("english",), ("german", "danish")))),),
)
which_language = Task(concept="language", answer=Choice)
show(Annotator(which_language), meeting)
```

```text
0 [segment:text] Ik ga de meeting cancellen.
  language (input): dutch
```

### Sequence tagging

The task is asked at every word. Only the entities have a label, and `otherwise` fills in the rest. Part-of-speech tagging works the same way.

```python
entity = Task(
    concept="entity",
    answer=Choice,
    asked_of="word",
    candidates=("person", "place", "none"),
    otherwise="none",
)
show(Annotator(entity, known=["language"]), anna)
```

```text
0 [segment:text] Anna houdt van Gent
  entity (0, 0 to 4): person
  entity (0, 5 to 10): none
  entity (0, 11 to 14): none
  entity (0, 15 to 19): place
```

### Language modelling

The label holds the text that is masked. The positions stay visible, the characters do not.

```python
masked = Task(concept="masked", answer=Text, asked_of="stretch")
show(Annotator(masked, known=["language"]), anna)
```

```text
0 [segment:text] Anna houdt van ____
  masked (0, 15 to 19): Gent
```

### Text generation

Translation is about the whole input. The answer is a new text, which the model predicts up to an end token. What the answer must be like, such as its language, is something the task expects. Only a translation whose label has that language is used as the answer, so the same sentence can serve several tasks.

```python
translation = Task(
    concept="translation",
    answer=Text,
    expects=(Token("language", "english"),),
)
to_french = replace(translation, expects=(Token("language", "french"),))
show(Annotator(translation, known=["language"]), anna)
show(Annotator(to_french, known=["language"]), anna)
```

```text
0 [segment:text] Anna houdt van Gent
  translation (input): Anna loves Ghent
0 [segment:text] Anna houdt van Gent
  translation (input): Anna aime Gand
```

Each character is a choice among all characters. They can be predicted one at a time, all at once, or in rounds. The data is the same for each strategy.

### Multiple inputs

For inference, the label is about both segments, which is the whole input.

```python
premise_pair = Record(
    segments=(
        Segment("premise", "Anna houdt van Gent"),
        Segment("hypothesis", "Anna kent Gent"),
    ),
    labels=(Label("inference", Choice("entailment")),),
)
inference = Task(
    concept="inference",
    answer=Choice,
    candidates=("entailment", "neutral", "contradiction"),
)
show(Annotator(inference), premise_pair)
```

```text
0 [segment:premise] Anna houdt van Gent
1 [segment:hypothesis] Anna kent Gent
  inference (input): entailment
```

Segments can also be in different languages. Then the language is a label of each segment, and the pair can be checked for its meaning and its languages:

```python
two_languages = Record(
    segments=(
        Segment("text", "Anna houdt van Gent"),
        Segment("text", "Anna loves Ghent"),
    ),
    labels=(
        Label("language", Choice("dutch"), At(0)),
        Label("language", Choice("english"), At(1)),
        Label("same_language", Choice("no")),
        Label("same_meaning", Choice("yes")),
    ),
)
language = Task(
    concept="language", answer=Choice, asked_of="segment",
    candidates=("dutch", "english", "french"),
)
same_meaning = Task(concept="same_meaning", answer=Choice, candidates=("yes", "no"))
same_language = Task(
    concept="same_language", answer=Choice, candidates=("yes", "no"),
    given_away_by=("language",),
)
show(Annotator(language), two_languages)
show(Annotator(same_meaning, same_language), two_languages)

try:
    Annotator(same_language, known=["language"])
except ValueError as error:
    print(error)
```

```text
0 [segment:text] Anna houdt van Gent
1 [segment:text] Anna loves Ghent
  language (0): dutch
  language (1): english
0 [segment:text] Anna houdt van Gent
1 [segment:text] Anna loves Ghent
  same_meaning (input): yes
  same_language (input): no
['language'] would give away same_language
```

The last line shows why `given_away_by` exists: knowing both languages answers whether they are the same.

### Comparison and ordering

A rank only says which segment comes before which. The task names two ends, and a higher rank lies closer to the high end. It works for any number of segments.

*Diagram: A rank places segments between two ends (Illustration: ordering sentences, and comparing answers)*

order · start · end · Tom kwam thuis · Hij at iets · Hij viel in slaap\
quality · bad · good · Dat weet ik niet. · Dat is Brussel.

```python
answers = Record(
    segments=(
        Segment("question", "Wat is de hoofdstad van België?"),
        Segment("answer", "Dat is Brussel."),
        Segment("answer", "Dat weet ik niet."),
    ),
    labels=(
        Label("quality", Rank(2), At(1)),
        Label("quality", Rank(1), At(2)),
    ),
)
quality = Task(
    concept="quality", answer=Rank, asked_of="segment", candidates=("bad", "good"),
)
show(Annotator(quality), answers)
```

```text
0 [segment:question] Wat is de hoofdstad van België?
1 [segment:answer] Dat is Brussel.
2 [segment:answer] Dat weet ik niet.
  quality (1): 2
  quality (2): 1
```

### Judging answers of a language model

One question with three answers can carry labels for several criteria at once. Two of them are relative, and one is absolute.

*Diagram: Three answers, judged on three criteria at once (Illustration: where the labels below ask each answer to land)*

What is the capital of Belgium? · A · Brussels. · B · Good question! The capital of Belgium is Brussels, a city with a long history. · C · The capital is Antwerp.\
correctness · wrong · right · C · A · B\
conciseness · wordy · concise · B · C · A\
usable · no · yes · C · A · B

```python
judged = Record(
    segments=(
        Segment("question", "What is the capital of Belgium?"),
        Segment("answer", "Brussels."),
        Segment("answer", "Good question! The capital of Belgium is Brussels, a city with a long history."),
        Segment("answer", "The capital is Antwerp."),
    ),
    labels=(
        Label("correctness", Rank(2), At(1)),
        Label("correctness", Rank(2), At(2)),
        Label("correctness", Rank(1), At(3)),
        Label("conciseness", Rank(3), At(1)),
        Label("conciseness", Rank(1), At(2)),
        Label("conciseness", Rank(2), At(3)),
        Label("usable", Choice("yes"), At(1)),
        Label("usable", Choice("yes"), At(2)),
        Label("usable", Choice("no"), At(3)),
    ),
)
correctness = Task(
    concept="correctness", answer=Rank, asked_of="segment", candidates=("wrong", "right"),
)
conciseness = Task(
    concept="conciseness", answer=Rank, asked_of="segment", candidates=("wordy", "concise"),
)
usable = Task(
    concept="usable", answer=Choice, asked_of="segment", candidates=("yes", "no"),
)
show(Annotator(correctness, conciseness, usable), judged)
```

```text
0 [segment:question] What is the capital of Belgium?
1 [segment:answer] Brussels.
2 [segment:answer] Good question! The capital of Belgium is Brussels, a city with a long history.
3 [segment:answer] The capital is Antwerp.
  correctness (1): 2
  correctness (2): 2
  correctness (3): 1
  conciseness (1): 3
  conciseness (2): 1
  conciseness (3): 2
  usable (1): yes
  usable (2): yes
  usable (3): no
```

The first two answers have the same rank for correctness, so nothing is said about which of them is more correct. The question gets no labels. It is only there to be read.

Other judgements fit the same form:

| Judgement | Segments | Label | What it says |
| --- | --- | --- | --- |
| Pick the best draft | a request, four drafts | rank on quality | draft 3, then 1, then 2 and 4 |
| Stay true to the source | a report, two summaries | rank on faithfulness | the summary without an invented figure is closer to `faithful` |
| Follow the instruction | “Answer in two sentences.”, two answers | rank on compliance | the answer of two sentences beats the one of five |
| Compare two prompts | a question, the old and the new answer | rank on helpfulness | the new answer is closer to `helpful` |
| Natural Dutch | two Dutch answers | rank on fluency | the one that reads like a translation is farther from `natural` |
| Send to a person or not | a question, one answer | choice, with a ranking | `check` first, then `reject`, then `accept` |

### Absolute and relative on the same space

Two texts can both be positive while one is clearly more so. Both facts are labels, and both use the token `sentiment:positive`:

```python
thanks = Record(
    segments=(
        Segment("text", "Good, thanks."),
        Segment("text", "Fantastic, thank you so much!"),
    ),
    labels=(
        Label("sentiment", Choice("positive"), At(0)),
        Label("sentiment", Choice("positive"), At(1)),
        Label("sentiment", Rank(1), At(0)),
        Label("sentiment", Rank(2), At(1)),
    ),
)
which_sentiment = replace(sentiment, asked_of="segment")
more_positive = Task(
    concept="sentiment", answer=Rank, asked_of="segment", candidates=("negative", "positive"),
)
show(Annotator(which_sentiment, more_positive), thanks)
```

```text
0 [segment:text] Good, thanks.
1 [segment:text] Fantastic, thank you so much!
  sentiment (0): positive
  sentiment (1): positive
  sentiment (0): 1
  sentiment (1): 2
```

Together these say that both texts are closest to `positive`, and that the second one is closer to it than the first.

### Putting segments in order

Putting shuffled sentences back in order is the same task with `start` and `end` as its ends:

```python
story = Record(
    segments=(
        Segment("text", "Daarna viel hij in slaap."),
        Segment("text", "Tom kwam moe thuis."),
        Segment("text", "Hij at snel iets."),
    ),
    labels=(
        Label("order", Rank(3), At(0)),
        Label("order", Rank(1), At(1)),
        Label("order", Rank(2), At(2)),
    ),
)
order = Task(
    concept="order", answer=Rank, asked_of="segment", candidates=("start", "end"),
)
show(Annotator(order), story)
```

```text
0 [segment:text] Daarna viel hij in slaap.
1 [segment:text] Tom kwam moe thuis.
2 [segment:text] Hij at snel iets.
  order (0): 3
  order (1): 1
  order (2): 2
```

### Linking: two answers at once

In dependency parsing, each word depends on another word, its head, in a certain way. That takes two answers of different kinds: a place and a choice. Both are about the same word, which is what links them.

*Diagram: Each word gets two answers: its head and its relation to it (Dependency parsing: two tasks asked of the same words)*

subject\
object\
case\
Anna · head: houdt · relation: subject\
houdt · head: the segment · relation: root\
van · head: Gent · relation: case\
Gent · head: houdt · relation: object

```python
parsed = Record(
    segments=(Segment("text", "Anna houdt van Gent"),),
    labels=(
        Label("head", At(0, 5, 10), At(0, 0, 4)),      # Anna depends on houdt
        Label("head", At(0), At(0, 5, 10)),            # houdt is the root
        Label("head", At(0, 15, 19), At(0, 11, 14)),   # van depends on Gent
        Label("head", At(0, 5, 10), At(0, 15, 19)),    # Gent depends on houdt
        Label("relation", Choice("subject"), At(0, 0, 4)),
        Label("relation", Choice("root"), At(0, 5, 10)),
        Label("relation", Choice("case"), At(0, 11, 14)),
        Label("relation", Choice("object"), At(0, 15, 19)),
    ),
)
head = Task(concept="head", answer=At, asked_of="word")
relation = Task(
    concept="relation", answer=Choice, asked_of="word",
    candidates=("root", "subject", "object", "case"),
)
show(Annotator(head, relation), parsed)
```

```text
0 [segment:text] Anna houdt van Gent
  head (0, 0 to 4): houdt
  head (0, 5 to 10): segment 0
  head (0, 11 to 14): Gent
  head (0, 15 to 19): houdt
  relation (0, 0 to 4): subject
  relation (0, 5 to 10): root
  relation (0, 11 to 14): case
  relation (0, 15 to 19): object
```

The two tasks can help each other: knowing the head narrows down the relation, and the other way round. This makes linking a natural place to show what CASPr gains from letting tasks see each other.

The approach relies on each word having one head. “Anna loves Ghent and lives in Ghent” gives Anna two relations, which would need labels about two places at once.

## 6. From answers to comparisons

Every kind of answer becomes the same thing: a list of comparisons, each saying that one distance must be smaller than another. The model then needs one loss for all tasks.

| Answer | Comparisons |
| --- | --- |
| `Choice` | the right candidate is closer than each other candidate |
| `Choice` that names what comes next | also: an answer named earlier is closer than one named later, and closer than all that are not named |
| `Text` | for each character to predict, the right one is closer than each other character |
| `At` | the right place is closer than each other possible place |
| `Rank` | for each pair, the higher one is closer to the high end, and the lower one to the low end |

### Star ratings: more signal from the same label

Ratings are separate values with an order, so one label says something about all five tokens.

*Diagram: A 4-star review must be closer to a rating the fewer steps away it is (One rating says something about all five tokens)*

the review · 1 · 2 · 3 · 4 · 5\
3 steps · 2 steps · 1 step · correct · 1 step · farthest · farther · near · nearest · near\
3 and 5 are both one step away, so nothing is said about which of them is closer.

Without the order, “4 stars” gives 4 comparisons: closer to 4 than to 1, 2, 3 and 5. With the order it gives 9.

The same holds for every ranked label. With six known languages, the label of “Ik ga de meeting cancellen.” gives 13 comparisons instead of 5.

### In code

A distance runs from the projection of a task at a place to a token, or to another place. The characters of a new text have no place in the input, so each gets a slot: its position in the text being written. The end token comes last.

A task without candidates needs to know which values exist. `SPACES` holds the ones known so far. With many values, a sample of them would be enough for each example.

```python
@dataclass(frozen=True)
class Slot:
    position: int           # in the text being written, not in the input


END = Token("character", "end")


@dataclass(frozen=True)
class Distance:
    concept: str            # the space
    at: At | Slot | None    # what is projected onto it
    to: Token | At


@dataclass(frozen=True)
class Comparison:
    nearer: Distance
    farther: Distance


def compare(example: Example, spaces: Mapping[str, Sequence[str]]) -> list[Comparison]:
    found: list[Comparison] = []

    def closer(concept: str, at: At | Slot | None, near: Token | At, far: Token | At) -> None:
        found.append(Comparison(Distance(concept, at, near), Distance(concept, at, far)))

    for target in example.targets:
        task, at, answer = target.task, target.at, target.answer
        if isinstance(answer, Choice):
            groups = [(answer.value,), *answer.then]
            named = {value for group in groups for value in group}
            options = task.candidates or spaces[task.concept]
            groups.append(tuple(value for value in options if value not in named))
            for nearer, farther in combinations(groups, 2):
                for near, far in product(nearer, farther):
                    closer(task.concept, at, Token(task.concept, near), Token(task.concept, far))
        elif isinstance(answer, Text):
            characters = [Token("character", character) for character in answer.value]
            options = [Token("character", character) for character in spaces["character"]]
            if at is None:    # a new text, which ends with the end token
                characters, options = [*characters, END], [*options, END]
            for n, right in enumerate(characters):
                here = Slot(n) if at is None else At(at.segment, at.start + n, at.start + n + 1)
                for other in options:
                    if other != right:
                        closer(task.concept, here, right, other)
        elif isinstance(answer, At):
            texts = [segment.text for segment in example.segments]
            options = places("segment", texts)
            if task.asked_of == "word":
                options += places("word", texts)
            for other in options:
                if other not in (answer, at):
                    closer(task.concept, at, answer, other)

    ranked = [target for target in example.targets if isinstance(target.answer, Rank)]
    for lower, higher in permutations(ranked, 2):
        if lower.task == higher.task and lower.answer.value < higher.answer.value:
            concept = lower.task.concept
            low, high = (Token(concept, end) for end in lower.task.candidates)
            found.append(Comparison(Distance(concept, higher.at, high), Distance(concept, lower.at, high)))
            found.append(Comparison(Distance(concept, lower.at, low), Distance(concept, higher.at, low)))
    return found


SPACES = {
    "character": " .ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "language": ("dutch", "german", "danish", "french", "english", "japanese"),
}


def comparisons_of(task: Task, record: Record) -> list[Comparison]:
    [example] = Annotator(task).annotate(record)
    return compare(example, SPACES)


for task, about in [(sentiment, anna), (rating, anna), (entity, anna), (masked, anna),
                    (translation, anna), (which_language, meeting), (head, parsed), (quality, answers),
                    (correctness, judged), (order, story)]:
    print(f"{task.concept:12}{len(comparisons_of(task, about))}")
```

```text
sentiment   2
rating      9
entity      8
masked      212
translation 918
language    13
head        12
quality     2
correctness 4
order       6
```

### The loss

A comparison costs nothing once it holds by a small margin. Otherwise the cost is how far it is from holding.

```python
def loss(comparisons: Sequence[Comparison], distance: Callable[[Distance], float],
         margin: float = 0.05) -> float:
    gaps = [max(0.0, distance(c.nearer) - distance(c.farther) + margin) for c in comparisons]
    return sum(gaps) / len(gaps)
```

The example below gives distances for a 4-star review. The right answer is nearest, but 1 star is closer than 2 stars. A label that only says “4” sees nothing wrong. The label that also ranks the other ratings does.

```python
distances = {"1": 0.7, "2": 0.9, "3": 0.5, "4": 0.3, "5": 0.6}
plain = Record(anna.segments, (Label("rating", Choice("4")),))

for name, record in [("plain", plain), ("ranked", anna)]:
    value = loss(comparisons_of(rating, record), lambda d: distances[d.to.value])
    print(f"{name:8}{value:.4f}")
```

```text
plain   0.0000
ranked  0.0278
```

## 7. The pipeline at a glance

Datasets look nothing alike. The pipeline turns them into the examples of section 4, so that one model can train on all of them side by side.

**Each difference between datasets or tasks is handled in exactly one place.** File formats stop at the source, column names stop at the adapter, and tasks are only known to the annotator.

*Diagram: Every dataset takes the same four steps, and only the annotator knows the task (The pipeline: chains of four steps, one sampler)*

Chain: one dataset prepared for one task · raw record · record · kept record\
Source · Where the data · comes from\
Adapter · What the fields · mean\
Filter · Which records · are usable\
Annotator · What to read · and predict\
Another chain: French data for the same task\
Another chain: Dutch data for entity recognition\
Weights: how often each chain is drawn\
Sampler · Which chain · comes next\
Model\
examples\
mixed examples

| Element | Takes | Gives |
| --- | --- | --- |
| **Source** | a file, dataset, generator or live feed | raw records |
| **Adapter** | one raw record | one record |
| **Filter** | one record | keep or drop |
| **Annotator** | one record and one or more tasks | examples |
| **Chain** | one of each of the above | a stream of examples |
| **Sampler** | chains and their weights | a mixed stream of examples |

*Diagram: One raw record becomes training examples for five tasks (One Dutch sentence, step by step)*

Source · zin: Anna houdt van Gent · namen: person none none place · engels: Anna loves Ghent · bewering: Anna kent Gent · sterren: 4 · relatie: 0\
Adapter · text · Anna houdt van Gent · labels · language: dutch · entity: Anna person, Gent place · translation: Anna loves Ghent · sentiment: positive · rating: 4\
Filter · long enough: yes, so the record is kept\
one task each\
Sentiment · positive\
Entities · one tag per word\
Masked text · the hidden word\
Translation · Anna loves Ghent\
Rating · 4 out of 5

## 8. Source: where records come from

A source hands over raw records on request. Every source supports one operation, `poll`: give me what you have now, and tell me where you stopped.

```python
@dataclass(frozen=True, kw_only=True)
class Batch[T]:
    records: tuple[T, ...]
    cursor: str | None = None    # where to resume, None if resuming is impossible
    exhausted: bool = False      # True only if nothing will ever follow


@runtime_checkable
class Source[T](Protocol):
    def poll(self, *, max_records: int, cursor: str | None = None) -> Batch[T]: ...
```

An empty batch that is not exhausted means “nothing right now”. `poll` never waits, so a quiet live feed cannot block training.

### Three families

Some sources can do more than `poll`. Those abilities are added on top, and no source has to pretend to have one it lacks.

*Diagram: Every source can be polled, and some can do more (Three families of sources)*

Source · poll: give me what you have now\
Open feed · adds nothing · Live streams · Files that keep growing · Not repeatable\
Seeded · adds a seed · Generated data · Repeatable by seed\
Indexed · adds a length and positions · txt, csv, jsonl, parquet · Published datasets · Repeatable by position

An indexed source needs only a length and access by position. `poll` follows from those two.

```python
class ListSource[T]:
    """An indexed source over records held in memory."""

    def __init__(self, records: Sequence[T]) -> None:
        self._records = tuple(records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> T:
        return self._records[index]

    def poll(self, *, max_records: int, cursor: str | None = None) -> Batch[T]:
        start = int(cursor or 0)
        stop = min(start + max_records, len(self))
        records = tuple(self[i] for i in range(start, stop))
        return Batch(records=records, cursor=str(stop), exhausted=stop == len(self))


sentences = ListSource([
    {"zin": "Anna houdt van Gent", "sterren": 4, "namen": "person none none place",
     "engels": "Anna loves Ghent", "bewering": "Anna kent Gent", "relatie": 0},
    {"zin": "Tom haat regen", "sterren": 1, "namen": "person none none",
     "engels": "Tom hates rain", "bewering": "Tom is dol op regen", "relatie": 2},
    {"zin": "Ja", "sterren": 3, "namen": "none",
     "engels": "Yes", "bewering": "Nee", "relatie": 2},
])

print(sentences.poll(max_records=1).records[0]["zin"], len(sentences))
```

```text
Anna houdt van Gent 3
```

File sources follow the same pattern. A file format is two independent choices: how bytes split into records (lines, table rows, blocks between blank lines) and how each piece is parsed (text, JSON, delimited fields). Combining the two covers txt, jsonl, csv, tsv and CoNLL without a separate design for each.

| A source decides | Examples |
| --- | --- |
| Which part to read | columns, first N records, header lines to skip |
| How to decode it | encoding, delimiter, which strings mean “missing” |
| What to do with broken records | stop or skip |

### Making a live feed repeatable

An open feed is a valid source, but a run that uses one cannot be replayed exactly. When replay matters, the feed is recorded first.

*Diagram: Recording a live feed makes it repeatable (From open feed to fixed view)*

Open feed\
Recorder\
poll\
append\
Log: only grows, never changes · 0 · 1 · 2 · 3 · 4 · 5 · 6 · ...\
0 · 1 · 2 · 3 · 4 · Fixed view: the first 5 records · an ordinary indexed source

The log never changes what it already holds, so the pair (log, number of records) identifies the data exactly.

## 9. Adapter: what the fields mean

An adapter turns one raw record into one record. Datasets with different columns each get their own adapter, so everything downstream is shared.

*Diagram: Different columns go in, one record type comes out (Two datasets, two adapters, one record type)*

Dutch dataset · zin · sterren · engels\
French dataset · phrase · note · anglais\
Its adapter · zin becomes the segment · sterren becomes label: rating · engels becomes label: translation · adds label: language\
Its adapter · phrase becomes the segment · note becomes label: rating · anglais becomes label: translation · adds label: language\
Record · segment · text · language · labels · rating, translation · open to any other label

An adapter is a list of small operations:

| Operation | What it does |
| --- | --- |
| `TakeSegment` | copies a text into a segment |
| `Take` | copies a field into a label |
| `Derive` | computes labels from the raw record |
| `Constant` | gives every record the same label |

```python
type Raw = Mapping[str, object]


@dataclass(frozen=True)
class TakeSegment:
    key: str
    into: str


@dataclass(frozen=True)
class Take:
    key: str
    into: str
    answer: type[Choice] | type[Text] = Choice
    at: At | None = None

    def labels(self, raw: Raw) -> Iterable[Label]:
        yield Label(self.into, self.answer(str(raw[self.key])), self.at)


@dataclass(frozen=True)
class Derive:
    into: str
    function: Callable[[Raw], Iterable[tuple[Answer, At | None]]]

    def labels(self, raw: Raw) -> Iterable[Label]:
        for answer, at in self.function(raw):
            yield Label(self.into, answer, at)


@dataclass(frozen=True)
class Constant:
    into: str
    answer: Answer
    at: At | None = None

    def labels(self, raw: Raw) -> Iterable[Label]:
        yield Label(self.into, self.answer, self.at)


class Adapter:
    def __init__(self, *operations: TakeSegment | Take | Derive | Constant) -> None:
        self._segments = [op for op in operations if isinstance(op, TakeSegment)]
        self._labels = [op for op in operations if not isinstance(op, TakeSegment)]
        if not self._segments:
            raise ValueError("an adapter needs at least one segment")
        self.provides = frozenset(op.into for op in self._labels)

    def adapt(self, raw: Raw) -> Record:
        segments = tuple(Segment(op.into, str(raw[op.key])) for op in self._segments)
        labels = tuple(label for op in self._labels for label in op.labels(raw))
        return Record(segments, labels)
```

An adapter states which labels it `provides`. That is what lets a mismatch with a task be caught before any data is read.

The dataset below serves two kinds of tasks, so it gets two adapters: one that gives a single segment, and one that pairs the sentence with a second one.

```python
def sentiment_of(raw: Raw) -> Iterable[tuple[Answer, At | None]]:
    stars = int(raw["sterren"])
    yield Choice("positive" if stars > 3 else "negative" if stars < 3 else "neutral"), None


def rating_of(raw: Raw) -> Iterable[tuple[Answer, At | None]]:
    stars = int(raw["sterren"])
    groups = [tuple(str(n) for n in range(1, 6) if abs(n - stars) == steps) for steps in range(1, 5)]
    yield Choice(str(stars), then=tuple(group for group in groups if group)), None


def entities_of(raw: Raw) -> Iterable[tuple[Answer, At | None]]:
    spans = words(str(raw["zin"]))
    for (start, end), name in zip(spans, str(raw["namen"]).split(), strict=True):
        if name != "none":
            yield Choice(name), At(0, start, end)


def translation_of(raw: Raw) -> Iterable[tuple[Answer, At | None]]:
    yield Text(str(raw["engels"]), (Token("language", "english"),)), None


def inference_of(raw: Raw) -> Iterable[tuple[Answer, At | None]]:
    yield Choice(("entailment", "neutral", "contradiction")[int(raw["relatie"])]), None


single = Adapter(
    TakeSegment("zin", "text"),
    Constant("language", Choice("dutch")),
    Derive("rating", rating_of),
    Derive("sentiment", sentiment_of),
    Derive("entity", entities_of),
    Derive("translation", translation_of),
)
paired = Adapter(
    TakeSegment("zin", "premise"),
    TakeSegment("bewering", "hypothesis"),
    Constant("language", Choice("dutch")),
    Derive("inference", inference_of),
)

for label in single.adapt(sentences[0]).labels:
    print(label.concept, label.answer, label.at)
```

```text
language Choice(value='dutch', then=()) None
rating Choice(value='4', then=(('3', '5'), ('2',), ('1',))) None
sentiment Choice(value='positive', then=()) None
entity Choice(value='person', then=()) At(segment=0, start=0, end=4)
entity Choice(value='place', then=()) At(segment=0, start=15, end=19)
translation Text(value='Anna loves Ghent', properties=(Token(key='language', value='english', features=()),)) None
```

## 10. Filter: which records are usable

A filter answers yes or no for one record. Every dataset produces the same kind of record, so a filter can be reused for all of them.

```python
class Filter(Protocol):
    def keep(self, record: Record) -> bool: ...


@dataclass(frozen=True)
class MinLength:
    characters: int

    def keep(self, record: Record) -> bool:
        return all(len(segment.text) >= self.characters for segment in record.segments)
```

Dividing data into training, validation and test sets is also a filter. The choice depends on a hash of the first segment’s text, so that text always lands in the same set, whatever its position, its dataset or its task.

```python
@dataclass(frozen=True)
class InSplit:
    split: Literal["train", "validation", "test"]

    def keep(self, record: Record) -> bool:
        digest = hashlib.sha256(record.segments[0].text.encode()).hexdigest()
        bucket = int(digest, 16) % 100
        actual = "test" if bucket < 10 else "validation" if bucket < 20 else "train"
        return actual == self.split


long_enough = MinLength(5)
print([long_enough.keep(single.adapt(raw)) for raw in sentences])
```

```text
[True, True, False]
```

## 11. Annotator: preparing records for a task

The annotator of section 4 combines records with tasks. Some tasks need no labels from the dataset, because the label can be made from the text itself. A `prepare` step does that.

**Masking** picks a random word and adds it as a label:

```python
class MaskWord:
    adds = frozenset({"masked"})

    def __init__(self, *, seed: int) -> None:
        self._random = random.Random(seed)

    def __call__(self, record: Record) -> Record:
        at = self._random.choice(places("word", [s.text for s in record.segments]))
        text = record.segments[at.segment].text[at.start:at.end]
        return replace(record, labels=(*record.labels, Label("masked", Text(text), at)))
```

**Shuffling** puts the segments in a random order, moves the labels along, and adds the original order as a label:

```python
class ShuffleSegments:
    adds = frozenset({"order"})

    def __init__(self, *, seed: int) -> None:
        self._random = random.Random(seed)

    def __call__(self, record: Record) -> Record:
        old = list(range(len(record.segments)))
        self._random.shuffle(old)
        new = {number: position for position, number in enumerate(old)}

        def move(at: At | None) -> At | None:
            return at and replace(at, segment=new[at.segment])

        moved = [
            Label(
                label.concept,
                move(label.answer) if isinstance(label.answer, At) else label.answer,
                move(label.at),
            )
            for label in record.labels
        ]
        ranks = [Label("order", Rank(n + 1), At(position)) for n, position in new.items()]
        return Record(tuple(record.segments[n] for n in old), (*moved, *ranks))


in_order = Record(
    segments=(
        Segment("text", "Tom kwam moe thuis."),
        Segment("text", "Hij at snel iets."),
        Segment("text", "Daarna viel hij in slaap."),
    ),
)
show(Annotator(order, prepare=ShuffleSegments(seed=1)), in_order)
```

```text
0 [segment:text] Hij at snel iets.
1 [segment:text] Daarna viel hij in slaap.
2 [segment:text] Tom kwam moe thuis.
  order (0): 2
  order (1): 3
  order (2): 1
```

Shuffling is needed for the ordering task, as the segment numbers would otherwise give the answer. It is also useful when segments have no order that matters, such as two sentences that may mean the same.

## 12. Chain: the steps that belong together

A chain connects one source, one adapter, any filters and one annotator. It pulls a record only when an example is requested, and refuses to start if the adapter does not provide the labels that the tasks need.

```python
class Chain:
    def __init__(self, name: str, *, source: Source, adapter: Adapter,
                 annotator: Annotator, filters: Sequence[Filter] = ()) -> None:
        missing = annotator.needs - adapter.provides
        if missing:
            raise ValueError(f"{name}: the adapter does not provide {sorted(missing)}")
        self.name = name
        self._source, self._adapter = source, adapter
        self._annotator, self._filters = annotator, filters
        self._cursor: str | None = None
        self._exhausted = False
        self._ready: deque[Example] = deque()

    def draw(self) -> Example | None:
        """The next example, or None if there is nothing right now."""
        while not self._ready and not self._exhausted:
            batch = self._source.poll(max_records=1, cursor=self._cursor)
            self._cursor, self._exhausted = batch.cursor, batch.exhausted
            if not batch.records:
                return None
            for raw in batch.records:
                record = self._adapter.adapt(raw)
                if all(rule.keep(record) for rule in self._filters):
                    self._ready.extend(self._annotator.annotate(record))
        return self._ready.popleft() if self._ready else None


chain = Chain("sentiment-nl", source=sentences, adapter=single, filters=[long_enough],
              annotator=Annotator(sentiment, known=["language"]))

while (example := chain.draw()) is not None:
    print(example.segments[0].text, "->", example.targets[0].answer.value)

try:
    Chain("quality-nl", source=sentences, adapter=single, annotator=Annotator(quality))
except ValueError as error:
    print(error)
```

```text
Anna houdt van Gent -> positive
Tom haat regen -> negative
quality-nl: the adapter does not provide ['quality']
```

The third sentence is missing because the filter dropped it: “Ja” is too short.

A task can have many chains, for instance one per language, per dataset or per difficulty level. Each is scheduled separately, and results are still reported per task.

## 13. Sampler: which chain comes next

The sampler picks a chain at random, in proportion to its weight, and draws one example from it. It asks each chain for its current weight and does not know how that weight came about.

*Diagram: Each chain has its own weight, whichever task it belongs to (Chains, their tasks and their weights)*

Task: translation · translation-nl · weight follows dataset size · translation-fr · weight follows dataset size · translation-de-hard · weight follows progress\
Task: entity · entity-nl · weight follows progress · entity-live-feed · weight is given\
Sampler · picks a chain · in proportion · to its weight\
One mixed · stream

| Weight | Comes from |
| --- | --- |
| Given | a fixed number |
| By size | the number of records in the source |
| Adaptive | training progress: high while a chain is unsolved, low once it is solved |

```python
class Weight(Protocol):
    def weight(self) -> float: ...


@dataclass(frozen=True)
class Given:
    value: float

    def weight(self) -> float:
        return self.value


@dataclass(frozen=True)
class BySize:
    source: Sequence
    exponent: float = 1.0    # 1 follows size, 0 ignores it, 0.5 sits in between

    def weight(self) -> float:
        return len(self.source) ** self.exponent


class Adaptive:
    """Updated during training: high while a chain is unsolved, low once it is solved."""

    def __init__(self, value: float = 1.0) -> None:
        self.value = value

    def weight(self) -> float:
        return self.value


class Sampler:
    def __init__(self, chains: Sequence[tuple[Chain, Weight]], *, seed: int) -> None:
        self._chains = chains
        self._random = random.Random(seed)

    def draw(self) -> tuple[str, Example] | None:
        waiting = list(self._chains)
        while waiting:
            weights = [weight.weight() for _, weight in waiting]
            if sum(weights) == 0:
                return None
            index = self._random.choices(range(len(waiting)), weights)[0]
            chain, _ = waiting.pop(index)
            if (example := chain.draw()) is not None:
                return chain.name, example
        return None
```

A chain with nothing to offer is skipped for that draw, so a quiet live feed never stalls the others. An open feed has no size, so its weight is given or adaptive.

## 14. The whole pipeline together

One sampler mixes six tasks from one dataset. Translation starts with four times the weight of the others. Halfway through, training reports progress on translation, and its weight drops to the same level.

```python
many = ListSource([sentences[0], sentences[1]] * 250)
progress = Adaptive(4.0)
known = ["language"]

setup = [
    ("sentiment", single, Annotator(sentiment, known=known), Given(1.0)),
    ("rating", single, Annotator(rating, known=known), Given(1.0)),
    ("entity", single, Annotator(entity, known=known), Given(1.0)),
    ("masked", single, Annotator(masked, known=known, prepare=MaskWord(seed=0)), Given(1.0)),
    ("translation", single, Annotator(translation, known=known), progress),
    ("inference", paired, Annotator(inference, known=known), Given(1.0)),
]
sampler = Sampler(
    [(Chain(name, source=many, adapter=adapter, annotator=annotator), weight)
     for name, adapter, annotator, weight in setup],
    seed=0,
)

print("start", Counter(sampler.draw()[0] for _ in range(400)))
progress.value = 1.0
print("later", Counter(sampler.draw()[0] for _ in range(400)))
```

```text
start Counter({'translation': 181, 'inference': 51, 'masked': 47, 'sentiment': 46, 'entity': 38, 'rating': 37})
later Counter({'sentiment': 81, 'entity': 76, 'translation': 72, 'rating': 61, 'masked': 55, 'inference': 55})
```

The mix follows the weights: translation goes from 181 of the first 400 examples to 72 of the next 400.

## 15. Design rules

1. **One place per difference.** Formats belong to the source, field meanings to the adapter, tasks to the annotator, and mixing to the sampler.
2. **Variation lives in data.** A new language is a new value, a new label is a new concept, and a new task is a new description. None of them needs a new class.
3. **Ask for as little as possible.** Each element relies only on the abilities it needs. A chain needs `poll`, and size-based weights need a length.
4. **Fail early.** A wrong task, a missing label or a leaking answer raises an error when the pipeline is built, wherever that is possible.
5. **Randomness is explicit.** Seeds are passed in from outside. With the same seeds, repeatable sources and the same history of weights, the sampler produces the same examples in the same order.
6. **Repeatability is known.** Every source is either repeatable or openly not, and a feed can be recorded to make it so.

| To add | Write |
| --- | --- |
| a dataset for an existing task | an adapter |
| a file format | a source |
| a quality rule | a filter |
| a task | a `Task`, plus an adapter operation if its label is new |
| labels made from the text itself | a prepare step |
| a mixing strategy | a weight |

## 16. Status

### Decided

**Inputs and labels**

- An input is a flat list of segments, not a tree.
- Words, premises and whole texts are all stretches of text. They need no structure of their own.
- A record has no field per task. Everything known about an input is a label, including its language.
- The weight of a feature is stored beside it in the token, not in the feature. Without one, it is 1.
- A premise or hypothesis is what a segment is (`segment:premise`), not a role it plays.
- Classification labels are about the whole input, tagging labels about a stretch, and labels can also be about one segment.
- The label of a masked text is the text that was masked.

**Tasks and loss**

- A task is a projection onto a space, and its label says what must be closer than what.
- The same distance-based loss covers related targets, such as star ratings, and comparisons between texts. Judging the output of language models is a main argument for this.
- `expects` states what the answer must be like, such as its language.
- Candidates are what an answer is compared with, not the only answers that exist.
- Which other answers come close is part of the label of an example, not of the task.
- A generated text is a prediction, not an extra segment. It is not limited to short text, and its strategy (one at a time, all at once, in rounds) is chosen later on evidence.
- Tasks asked together can see each other, with those links randomly blocked in training.
- A task is placed at a start and an end, without mixing in what the model computed there.
- The loss is divided by the number of candidates.
- Tasks about two separate places at once are future work.

**Pipeline**

- The chain is what gets scheduled. Tasks group chains for reporting.
- Live feeds are valid sources, even though they cannot be repeated.
- The sampler does not care whether a weight is given, inferred or adaptive.
- Seeds always come from outside the source.

### Proposed, not confirmed

These choices were made to get a complete, working design. Each can still change.

| Proposal | Why | Alternative |
| --- | --- | --- |
| Four kinds of answers: choice, text, place, rank | separates classification from generation, and covers every task discussed | fewer kinds, with place or rank left out of the first version |
| `At` as an answer | needed for dependency parsing and question answering | leave both out of scope |
| A rank compares distances to both ends | uses the same comparisons as every other answer | compare only the distance to the high end |
| A generated text always ends with an end token, also in training | the model learns where to stop | estimate the length, or let the user give it |
| `otherwise` fills in unlabelled words | datasets only list the entities | store `none` for each word |
| `given_away_by` lists labels that reveal an answer | a leak is caught when the pipeline is built | leave it to whoever sets up the task |
| Masking and shuffling are a prepare step | they create labels, and need a seed | do it in the adapter, or in the source |
| Splitting on a hash of the first segment | the same text never ends up in two sets | hash all segments, or split per dataset |
| One sampler over chains, no separate mixing of sources | several datasets for one task are simply several chains | mix sources inside a chain |
| Segments are unordered unless a task says otherwise | an order that is not declared could be learned by accident | ordered unless stated otherwise |
| A task without candidates compares with every known value of its concept | a new language needs no change to the task | always list the candidates |
| Two tasks can share a concept, one absolute and one relative | both kinds of labels then shape the same tokens | a separate concept for each |

## 17. Open questions

### How the model reads segments

1. **Which segments can see each other?** Three versions are worth comparing:
   - every character sees every other character
   - characters see only their own segment and its token, and segment tokens see each other
   - as the second, but characters also see the tokens of other segments

   The second is cheaper and avoids confusion between positions. Its risk is that everything one segment knows about another passes through a single token, while inference and translation often depend on comparing words. The data is the same for all three.
2. **How does a position name its segment?** A start and an end alone match a stretch in every segment, so a third item is needed. It could be the segment’s number, or a random one that only says “same segment or not”. For unordered segments, shuffled numbers would do the same.
3. **How do rotary positions work with three items?** This has not been worked out.
4. **Where is a task about the whole input placed?** With one segment it can span the text. With several, there is no single start and end.
5. **How does a segment show whether its order matters?** An example does not carry this yet.

### Labels and tasks

6. **What is a word?** The code splits on spaces and punctuation. That does not work for Chinese and Japanese, and is debatable for Arabic. Tagging every character is an alternative.
7. **How are entities of several words kept apart?** Asking per word gives “New” and “York” each the label `place`, but does not say they are one entity. Two entities side by side look the same as one long one. Options are begin and inside labels, or asking for the end of the entity as a place.
8. **What if stretches overlap?** The first label found wins now. An organisation that contains a place name needs both.
9. **How does an answer cover several words?** For question answering, the answer is a stretch. The code only compares single words and whole segments. Asking for the start and the end separately is one way.
10. **Is “no label” the same as “none”?** `otherwise` assumes that every entity in a labelled dataset was marked. Partly labelled data would teach the model wrong answers.
11. **Can an input have several correct answers?** Several topics, or two good translations, do not fit yet.
12. **Do features apply to stretches?** A given label is only used when it is about the whole input or a whole segment. Giving part-of-speech tags as features for another task is not possible yet.
13. **Should a feature be left out at random?** A label that is always given in training may be missing when the model is used.

### Loss

14. **How do comparisons add up?** One masked word gives over 200 comparisons and one sentiment label gives 2. Averaging per example, as the code does, keeps examples equal in weight, but not targets within an example.
15. **How large is the margin?** One small margin is used for everything. More steps away could ask for a larger one, which would say how much closer instead of only closer.
16. **How much does a close call count?** A ranking says who came first, not by how much. Six votes against five and ten against one give the same label. The margin, or a weight per comparison, could carry that difference.
17. **Do rankings add anything to features?** Tokens that share features already lie close together. An experiment can compare the right answer alone, features, rankings, and both.
18. **What if the right answer is not among the known values?** A text in an unknown language still lands nearest to some token. A largest allowed distance, or a token for “none of these”, could catch that.

### Relative labels

19. **Do compared texts see each other?** If not, each text gets a score that also means something on its own. If so, the comparison may be better, but only holds within that pair. Both should see the question they answer.
20. **How are texts in different records compared?** A rank compares segments of one record. A 5-star review should also be closer to 5 than a 4-star review elsewhere, which needs comparisons across a batch.
21. **Can absolute and relative labels share one space without conflict?** They come from different people and different scales.
22. **What is new compared to reward models?** Small ones exist, such as TinyRM, so size alone is not a claim. What needs evidence is that one model handles many criteria, absolute and relative labels, and several languages. This work should be read closely before any claim is written down.

### Generation

23. **How many characters are predicted?** Writing one character at a time can simply stop at the end token. Predicting all characters at once needs a number of positions beforehand. If training always uses the exact length, that gives the length away, so it needs positions to spare.
24. **What happens after the end token?** Positions to spare can be ignored in the loss, or have the end token as their answer too.
25. **How is written text kept apart from the input?** To predict the next character, the model must see the ones it already wrote. Their positions also start at 0, so something has to tell them apart from the input.
26. **What are “all characters”?** With Chinese and Japanese the set grows from hundreds to thousands, which changes the cost of each comparison.

### Tasks that help each other

27. **How much does it help?** Dependency parsing can show it: the same model, with and without links between head and relation.
28. **Can answers contradict each other?** Links help, but do not guarantee a valid tree in dependency parsing. A final step could pick the best valid combination.
29. **Which tasks are asked together?** An annotator accepts several, but nothing decides yet which combinations to train on, or how the sampler counts them.

### Pipeline

30. **How do related texts stay in one set?** The split looks at the first segment only. The same sentence as a hypothesis elsewhere can end up in another set. A translation of a test sentence is a similar risk.
31. **What happens when a finite chain runs out?** It stops now. Training longer needs chains that start again, in a new order.
32. **How is adaptive weighting measured?** The idea is to track how much the projections of the same validation items still move. The formula, the size of that set and a minimum weight are open. That it never hurts is an assumption to check.
33. **Where does each record come from?** Examples do not carry their source or position yet, which is needed to trace a bad example back.
34. **How are weight changes recorded?** Without them, a run with adaptive weights cannot be repeated.
35. **How are examples batched?** Different lengths, numbers of segments and numbers of targets have to fit together. This has not been designed.

### Scope

36. **Which tasks are core, and which are showcases?** Inference and generation are core. Judging the output of language models with relative labels fits the goal of triage and validation, and is a strong candidate for a third core experiment. Sentence ordering and dependency parsing look better as showcases.
37. **Which datasets?** Each kind of task needs at least one, and preferably one that covers several languages.

### Where to continue

The first five questions decide how the model reads its input, so they come before building it. Questions 14 and 20 decide the shape of the loss. Most others can wait until one task trains.
