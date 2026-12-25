"""Trains a model until a rule ends it.

Spec: specs/training/fit.md
"""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor

from caspr.core.requests import Example
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import Batch, make_batch
from caspr.model.caspr import CasprModel
from caspr.model.predictor import Predictor
from caspr.objective.hinge import Objective
from caspr.training.stopping import Progress, StopReason, StopRule, first_reason

type OnRound = Callable[[int], None]


class Course(Protocol):
    """Decides what every round trains on. Examples are known by their position in one list."""

    @property
    def steps(self) -> int:
        """How many batches every round has."""

    @property
    def watched(self) -> Sequence[int]:
        """Examples that are not trained on, and whose answers decide what comes next."""

    def plan(self, number: int, /) -> Sequence[Sequence[int]]:
        """Return the batches of a round. Asked once per round, in order."""

    def everything(self) -> Sequence[Sequence[int]]:
        """Return all training examples once, in batches."""

    def observe(self, answers: Sequence[str], /) -> None:
        """Take the answers on the watched examples, after every round."""

    def state(self) -> dict[str, object]:
        """Return what is needed to continue later, as plain values."""

    def restore(self, state: Mapping[str, object], /) -> None:
        """Continue from there."""


@dataclass(frozen=True, kw_only=True)
class FitSettings:
    """How to train. The last round is always set, so that training ends."""

    rounds: int
    seed: int
    learning_rate: float
    weight_decay: float
    clip: float = 1.0


@dataclass(frozen=True, kw_only=True)
class Outcome:
    """Why training ended, and what it took."""

    reason: StopReason
    progress: Progress


@dataclass(frozen=True, kw_only=True)
class Lesson:
    """A batch with the right answers, as positions in its list of candidates."""

    batch: Batch
    answers: Tensor
    characters: int

    def to(self, device: torch.device) -> Lesson:
        """Copy everything to a device."""
        return replace(self, batch=self.batch.to(device), answers=self.answers.to(device))


def make_lesson(examples: Sequence[Example], vocabulary: Vocabulary) -> Lesson:
    """Turn examples into tensors."""
    batch = make_batch([example.request for example in examples], vocabulary)
    answers = torch.tensor([batch.candidate_tokens.index(example.answer) for example in examples])
    return Lesson(batch=batch, answers=answers, characters=sum(example.request.input.length for example in examples))


def fit(  # noqa: PLR0913, these are the parts that experiments exchange
    model: CasprModel,
    examples: Sequence[Example],
    vocabulary: Vocabulary,
    *,
    objective: Objective,
    course: Course,
    rules: Sequence[StopRule],
    settings: FitSettings,
    on_round: OnRound = lambda _: None,
    checkpoint: Path | None = None,
) -> Outcome:
    """Train the model in place.

    `on_round` is called after every round, with its number, counting from 1. With a checkpoint, everything is saved
    there after every round, and if the file is there already, training goes on from it.
    """
    training = _Training(model, examples, vocabulary, objective, course, rules, settings)
    if checkpoint is not None and checkpoint.exists():
        training.load(checkpoint)
    while training.reason is None and training.rounds < settings.rounds:
        training.do_round()
        on_round(training.rounds)
        if checkpoint is not None:
            training.save(checkpoint)
    return Outcome(reason=training.reason or "rounds", progress=training.progress)


def rate_at(step: int, *, steps: int) -> float:
    """Return the share of the learning rate at this step: up in the first tenth, then down along a cosine."""
    up = max(1, round(steps / 10))
    if step < up:
        return (step + 1) / up
    return (1 + math.cos(math.pi * (step - up) / max(1, steps - up))) / 2


class _Training:
    """Everything that changes during training, so that it can be saved and loaded."""

    def __init__(  # noqa: PLR0913, PLR0917, only called by the function above
        self,
        model: CasprModel,
        examples: Sequence[Example],
        vocabulary: Vocabulary,
        objective: Objective,
        course: Course,
        rules: Sequence[StopRule],
        settings: FitSettings,
    ) -> None:
        card = torch.cuda.is_available()
        self.reason: StopReason | None = None
        self.progress = Progress()
        self.rounds = 0  # that are finished
        self._device = torch.device("cuda" if card else "cpu")
        self._model = model.to(self._device)
        self._examples = examples
        self._vocabulary = vocabulary
        self._objective = objective
        self._course = course
        self._rules = rules
        self._settings = settings
        self._optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        # Half precision saves memory on a graphics card. Its small gradients would become zero without scaling
        self._half = torch.autocast(self._device.type, dtype=torch.float16, enabled=card)
        self._scaler = torch.GradScaler(self._device.type, enabled=card)
        self._started = time.monotonic()
        self._hours_before = 0.0  # in earlier parts of the same run
        self._suspects: Sequence[int] = ()  # the examples that gave loss at the last check, to be checked first

    def do_round(self) -> None:
        """Train on what the course plans, until a rule applies. Then show the course the answers it asks for."""
        plan = self._course.plan(self.rounds)
        # Every round has its own seed, so that going on after a break gives the same numbers as not stopping
        torch.manual_seed(self._settings.seed * 1_000_003 + self.rounds)
        self._model.train()
        for positions in plan:
            self._step(self._lesson(positions))
            self.reason = first_reason(self._rules, self.progress)
            if self.reason is not None:
                break
        else:
            self.progress = replace(self.progress, loss_left=self._loss_left())
            self.reason = first_reason(self._rules, self.progress)
        watched = [self._examples[position].request for position in self._course.watched]
        given = Predictor(model=self._model, vocabulary=self._vocabulary).predict_all(watched)
        self._course.observe([str(prediction.answer) for prediction in given])
        self.rounds += 1

    def save(self, checkpoint: Path) -> None:
        """Write next to the old file first, so that breaking off halfway leaves the old one whole."""
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        unfinished = checkpoint.with_suffix(".unfinished")
        state = {
            "model": self._model.state_dict(),
            "optimizer": self._optimizer.state_dict(),
            "scaler": self._scaler.state_dict(),
            "course": self._course.state(),
            "progress": asdict(self.progress),
            "reason": self.reason,
            "rounds": self.rounds,
            "suspects": list(self._suspects),
        }
        torch.save(state, unfinished)
        unfinished.replace(checkpoint)

    def load(self, checkpoint: Path) -> None:
        """Go on from there."""
        state: dict[str, Any] = torch.load(checkpoint, map_location=self._device, weights_only=True)
        self._model.load_state_dict(state["model"])
        self._optimizer.load_state_dict(state["optimizer"])
        self._scaler.load_state_dict(state["scaler"])
        self._course.restore(state["course"])
        self.progress = Progress(**state["progress"])
        self.reason = state["reason"]
        self.rounds = state["rounds"]
        self._suspects = state["suspects"]
        self._hours_before = self.progress.hours

    def _lesson(self, positions: Sequence[int]) -> Lesson:
        return make_lesson([self._examples[position] for position in positions], self._vocabulary).to(self._device)

    def _step(self, lesson: Lesson) -> None:
        settings, progress = self._settings, self.progress
        share = rate_at(progress.steps, steps=settings.rounds * self._course.steps)
        for group in self._optimizer.param_groups:
            group["lr"] = settings.learning_rate * share
        self._optimizer.zero_grad()
        with self._half:
            loss = self._objective(self._model(lesson.batch), lesson.answers).mean()
        self._scaler.scale(loss).backward()
        self._scaler.unscale_(self._optimizer)  # before clipping, which looks at the real size
        torch.nn.utils.clip_grad_norm_(self._model.parameters(), settings.clip)
        self._scaler.step(self._optimizer)
        self._scaler.update()
        self.progress = replace(
            progress,
            steps=progress.steps + 1,
            examples=progress.examples + len(lesson.answers),
            characters=progress.characters + lesson.characters,
            hours=self._hours_before + (time.monotonic() - self._started) / 3600,
        )

    def _loss_left(self) -> bool:
        """Look until one batch gives loss, beginning with the one that did last time."""
        self._model.eval()
        with torch.no_grad():
            for positions in (self._suspects, *self._course.everything()):
                if positions:
                    lesson = self._lesson(positions)
                    if self._objective(self._model(lesson.batch), lesson.answers).any():
                        self._suspects = positions
                        break
            else:
                self._suspects = ()
        self._model.train()
        return bool(self._suspects)
