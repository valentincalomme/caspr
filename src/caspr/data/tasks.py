"""Says what to ask about a record, and turns records into examples.

Spec: specs/data/tasks.md
"""

import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Literal, Protocol

from caspr.core.requests import END, Blank, Example, Input, NewText, PlacedToken, Rank, Ranked, Target
from caspr.core.tokens import Token
from caspr.data.placeholders import hide
from caspr.data.records import At, Choice, Label, Record, Text
from caspr.data.segments import InputBuilder, SegmentInput, Shown

YES, NO = Token(answer="yes"), Token(answer="no")

type Where = Literal["input", "segment", "word", "stretch"]
type Spaces = Mapping[str, tuple[str, ...]]  # the values that are known, by concept


@dataclass(frozen=True, kw_only=True)
class Task:
    """What is asked, and what kind of answer it has. The concept is also the name of the label with the answer.

    - `asked_of`: "stretch" asks only where a label is, and "word" at every word.
    - `candidates`: what an answer is compared with. None means every known value of the concept, or for a text every
      known character. For a rank, they are the low and the high end.
    - `space`: the key of the candidates, if it isn't the concept, as in `answer:yes`.
    - `otherwise`: the choice at places without a label.
    - `expects`: what the answer has to be like. A text without these properties is not used.
    - `given_away_by`: the labels that would reveal the answer.
    """

    concept: str
    answer: type[Choice | Text | Rank]
    asked_of: Where = "input"
    candidates: tuple[str, ...] = ()
    space: str | None = None
    otherwise: str | None = None
    expects: frozenset[Token] = frozenset()
    given_away_by: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Refuse a description that contradicts itself."""
        problem = None
        if self.answer is Rank and len(self.candidates) != 2:  # noqa: PLR2004, two ends
            problem = "a rank needs a low and a high end"
        elif self.answer is Rank and self.asked_of == "input":
            problem = "a rank compares places, so it can't be asked of the whole input"
        elif len(self.candidates) == 1:
            problem = "one candidate leaves nothing to choose"
        elif self.answer is not Choice and self.otherwise is not None:
            problem = "only a choice can have an answer where there is no label"
        elif self.answer is not Text and self.expects:
            problem = "only a text can have properties that are expected"
        elif self.answer is Text and self.asked_of not in {"input", "stretch"}:
            problem = "a text is written for the whole input, or found in a stretch"
        elif self.otherwise is not None and self.candidates and self.otherwise not in self.candidates:
            problem = f"'{self.otherwise}' is not a candidate"
        if problem is not None:
            msg = f"the task '{self.concept}': {problem}"
            raise ValueError(msg)

    @property
    def writes(self) -> bool:
        """Whether the answer is a text that is not in the input."""
        return self.answer is Text and self.asked_of == "input"

    @property
    def token(self) -> Token:
        """The token that is placed on the input. It says what the answer has to be like."""
        return Token(features={"expects": sorted(self.expects, key=str)}, task=self.concept)

    @property
    def given_away(self) -> frozenset[str]:
        """The keys of everything that would reveal the answer."""
        return self.given_away_by | {self.concept, self.space or self.concept}

    def options(self, spaces: Spaces) -> tuple[Token, ...]:
        """Return the candidates as tokens."""
        if self.answer is Text:
            return tuple(Token(character=one) for one in self.candidates or spaces["character"])
        known = dict.fromkeys(self.candidates or spaces.get(self.concept, ()))
        if self.otherwise is not None:
            known[self.otherwise] = None
        return tuple(map(self._token, known))

    def ranked(self, choice: Choice) -> Ranked:
        """Turn a choice into tokens."""
        then = tuple(tuple(map(self._token, group)) for group in choice.then)
        return Ranked(answer=self._token(choice.value), then=then)

    def places(self, record: Record) -> list[tuple[At | None, Choice | Text | Rank]]:
        """Find where the task can be asked about this record, and the right answers. Of several labels, the first.

        Ranks that are all the same say nothing, so then there is no place to ask.
        """
        found = self._find(record)
        ranks = {answer.value for _, answer in found if isinstance(answer, Rank)}
        return [] if self.answer is Rank and len(ranks) == 1 else found

    def _find(self, record: Record) -> list[tuple[At | None, Choice | Text | Rank]]:
        labels = [label for label in record.about(self.concept) if isinstance(label.answer, self.answer)]
        labels = [one for one in labels if not isinstance(one.answer, Text) or self.expects <= one.answer.properties]
        if self.asked_of == "stretch":
            return [(label.at, label.answer) for label in labels if label.at is not None]
        found: list[tuple[At | None, Choice | Text | Rank]] = []
        for place in self._everywhere(record):
            answer = next((label.answer for label in labels if _is_about(label, place)), None)
            if answer is None and self.otherwise is not None:
                answer = Choice(self.otherwise)
            if answer is not None:
                found.append((place, answer))
        return found

    def _everywhere(self, record: Record) -> Sequence[At | None]:
        match self.asked_of:
            case "input":
                return [None]
            case "segment":
                return [At(number) for number in range(len(record.segments))]
            case _:
                return record.words()

    def _token(self, value: str) -> Token:
        return Token(f"{self.space or self.concept}:{value}")


def _is_about(label: Label, place: At | None) -> bool:
    return label.at is None if place is None else label.at is not None and label.at.covers(place)


class Prepare(Protocol):
    """Changes a record before anything is asked, and adds labels that follow from the text itself."""

    @property
    def adds(self) -> frozenset[str]:
        """The concepts of the labels that it adds."""

    def fits(self, record: Record, /) -> bool:
        """Say whether this can be done to a record. Always the same answer for the same record."""

    def __call__(self, record: Record, others: Sequence[Record], /, *, rng: random.Random) -> Record:
        """Return a changed copy. The others are all records of the same split that fit."""


class Blanks(Protocol):
    """Says what is asked for in training if a text has to be written, one character or more at a time."""

    @property
    def varies(self) -> bool:
        """Whether other random numbers give other blanks."""

    def blanks(self, length: int, /, *, rng: random.Random) -> Sequence[Blank]:
        """Return the places that are asked for, and what each sees. The text has this length, and then ends."""


@dataclass(frozen=True, kw_only=True)
class Annotator:
    """Turns a record into examples. It is the only part of the pipeline that knows about tasks.

    Everything that several tasks ask at the same time is in one example. `known` lists the labels that the model is
    told, as features of the segments that they are about. A task that writes a text needs a `producer`.
    """

    tasks: tuple[Task, ...]
    known: tuple[str, ...] = ()
    prepare: Prepare | None = None
    producer: Blanks | None = None
    build: InputBuilder = field(default_factory=SegmentInput)

    def __post_init__(self) -> None:
        """Refuse to ask nothing, and to tell the answer."""
        if not self.tasks:
            msg = "an annotator needs at least one task"
            raise ValueError(msg)
        for task in self.tasks:
            leaks = sorted(task.given_away & set(self.known))
            if leaks:
                msg = f"the task '{task.concept}' would be given away by what is known: {', '.join(leaks)}"
                raise ValueError(msg)
            if task.writes and self.producer is None:
                msg = f"the task '{task.concept}' writes a text, so the annotator needs a producer"
                raise ValueError(msg)

    @property
    def needs(self) -> frozenset[str]:
        """The labels that the data has to provide."""
        made = frozenset[str]() if self.prepare is None else self.prepare.adds
        return frozenset({*(task.concept for task in self.tasks), *self.known}) - made

    @property
    def varies(self) -> bool:
        """Whether other random numbers give other examples."""
        return self.prepare is not None or (self.producer is not None and self.producer.varies)

    def usable(self, records: Iterable[Record]) -> list[Record]:
        """Return the records about which something can be asked."""
        if self.prepare is None:
            return [record for record in records if any(task.places(record) for task in self.tasks)]
        return [record for record in records if self.prepare.fits(record)]

    def annotate(
        self, record: Record, others: Sequence[Record], /, *, spaces: Spaces, rng: random.Random
    ) -> list[Example]:
        """Make the examples of one usable record. Every text that has to be written is one."""
        if self.prepare is not None:
            record = self.prepare(record, others, rng=rng)
        asked = [(task, *found) for task in self.tasks for found in task.places(record)]
        placed = [(task, at, answer) for task, at, answer in asked if at is not None or not isinstance(answer, Text)]
        written = [(task, answer) for task, at, answer in asked if at is None and isinstance(answer, Text)]
        examples = []
        if placed:
            hidden = [at for _, at, answer in placed if isinstance(answer, Text) and at is not None]
            text = self.build(self._shown(record, hidden))
            targets = [one for asked in placed for one in _targets(*asked, text, spaces)]
            examples.append(Example(input=text, targets=tuple(targets)))
        if self.producer is not None:
            for task, answer in written:
                new = self.new_text(task, record, spaces=spaces)
                blanks = self.producer.blanks(len(answer.value), rng=rng)
                examples.append(Example(input=new.input, targets=_written(new, answer.value, blanks)))
        return examples

    def new_text(self, task: Task, record: Record, /, *, spaces: Spaces) -> NewText:
        """Say what has to be written about this record, for a producer to do with a trained model."""
        text = self.build(self._shown(record, ()))
        return NewText(input=text, task=task.token, candidates=(*task.options(spaces), END))

    def _shown(self, record: Record, hidden: Sequence[At]) -> list[Shown]:
        """Tell what is known about each segment. A label about the whole record holds for all of them.

        What a placeholder says is hidden if it reveals an answer.
        """
        secret = frozenset(key for task in self.tasks for key in task.given_away)
        shown = []
        for number, segment in enumerate(record.segments):
            known = [
                Token(f"{label.concept}:{label.answer.value}")
                for concept in self.known
                for label in record.about(concept)
                if isinstance(label.answer, Choice) and label.at in {None, At(number)}
            ]
            places = frozenset(
                place for at in hidden if at.segment == number for place in range(at.start or 0, at.end or 0)
            )
            shown.append(
                Shown(
                    token=Token(features=known, segment=segment.name),
                    text=segment.text,
                    hidden=places,
                    placeholders=tuple(replace(one, token=hide(one.token, secret)) for one in segment.placeholders),
                )
            )
        return shown


def _targets(task: Task, at: At | None, answer: Choice | Text | Rank, text: Input, spaces: Spaces) -> list[Target]:
    """Place a task where it is asked. Of a hidden text, every character is asked for."""
    if at is None:
        segment, start, end = None, 0, text.length
    else:
        length = text.segment_lengths[at.segment]
        segment, start, end = at.segment, at.start or 0, length if at.end is None else at.end
    options = task.options(spaces)

    def on(start: int, end: int, right: Ranked | Rank) -> Target:
        placed = PlacedToken(token=task.token, segment=segment, start=start, end=end)
        return Target(task=placed, candidates=options, right=right)

    match answer:
        case Choice():
            return [on(start, end, task.ranked(answer))]
        case Rank():
            return [on(start, end, answer)]
        case Text():  # pragma: no branch, there is no other kind
            return [
                on(place, place + 1, Ranked(answer=Token(character=character)))
                for place, character in enumerate(answer.value, start)
            ]


def _written(new: NewText, text: str, blanks: Sequence[Blank]) -> tuple[Target, ...]:
    """Ask for some places of a text, with the right characters at those that they see. After the text comes the end."""
    last = max(max((blank.place, *blank.seen)) for blank in blanks)
    right = [*(Token(character=character) for character in text), *[END] * (last + 1 - len(text))]
    placed = [new.put(place, token) for place, token in enumerate(right)]
    return tuple(
        Target.of(new.ask(blank.place, [placed[place] for place in blank.seen]), right[blank.place]) for blank in blanks
    )


def make_examples(annotator: Annotator, records: Sequence[Record], *, spaces: Spaces, seed: str) -> list[Example]:
    """Make all examples of these records, which have to be of one split."""
    usable = annotator.usable(records)
    return [
        example
        for number, record in enumerate(usable)
        for example in annotator.annotate(record, usable, spaces=spaces, rng=_rng(seed, number))
    ]


class RenewedExamples:
    """Other examples in every round, for an annotator that varies. An example is only made when it is needed.

    The position of an example says which record it is about, in every round. If nothing can be asked about a record in
    some round, because the words are gone that the task is about, the example of the first round returns.
    """

    def __init__(self, annotator: Annotator, records: Sequence[Record], *, spaces: Spaces, seed: str) -> None:
        """Take the records of one split."""
        self._annotator = annotator
        self._usable = annotator.usable(records)
        self._spaces = spaces
        self._seed = seed
        self._first = self._about(seed)
        self._places = [
            (number, place) for number in range(len(self._usable)) for place in range(len(self._first(number)))
        ]

    def __len__(self) -> int:
        """Return how many examples there are, which is the same in every round."""
        return len(self._places)

    def in_round(self, number: int) -> Callable[[int], Example]:
        """Return what gives the example at a position. The first round, 0, has those of `make_examples`."""
        about = self._about(self._seed if number == 0 else f"{self._seed}, round {number}")

        def example(position: int) -> Example:
            record, place = self._places[position]
            made = about(record)
            return made[place] if place < len(made) else self._first(record)[place]

        return example

    def _about(self, seed: str) -> Callable[[int], list[Example]]:
        @cache
        def about(number: int) -> list[Example]:
            return self._annotator.annotate(
                self._usable[number], self._usable, spaces=self._spaces, rng=_rng(seed, number)
            )

        return about


def _rng(seed: str, number: int) -> random.Random:
    return random.Random(f"{seed}, record {number}")  # noqa: S311, this is not about secrets
