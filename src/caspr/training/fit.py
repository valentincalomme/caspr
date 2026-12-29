"""Trains a model until a rule ends it.

Spec: specs/training/fit.md
"""

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from torch import Tensor

from caspr.core.requests import Example, compare
from caspr.core.vocabulary import ROWS, Symbol, Vocabulary, symbols_of
from caspr.model.batch import Batch, make_batch
from caspr.model.caspr import CasprModel
from caspr.model.identity import SymbolTable
from caspr.model.predictor import Predictor
from caspr.objective.hinge import Objective
from caspr.training.stopping import Progress, StopReason, StopRule, first_reason

type InRound = Callable[[int], Callable[[int], Example]]  # from a round to what gives the example at a position
type OnRound = Callable[[int], None]
type Symbols = Literal["all", "new", "none"]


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
    """How to train. The last round is always set, so that training ends.

    `symbols` says whose embeddings learn: those of all symbols, only of those that were not in the vocabulary yet, or
    none. With none, the vocabulary doesn't grow either, and what is new stays unknown.
    """

    rounds: int
    seed: int
    learning_rate: float
    weight_decay: float
    clip: float = 1.0
    symbols: Symbols = "all"


@dataclass(frozen=True, kw_only=True)
class Outcome:
    """Why training ended, and what it took."""

    reason: StopReason
    progress: Progress


@dataclass(frozen=True, kw_only=True)
class Lesson:
    """A batch with everything that has to hold about its distances: the first is smaller than the second.

    Both are numbers in the table of distances, read row by row.
    """

    batch: Batch
    nearer: Tensor
    farther: Tensor
    examples: int
    characters: int

    def to(self, device: torch.device) -> Lesson:
        """Copy everything to a device."""
        return replace(
            self, batch=self.batch.to(device), nearer=self.nearer.to(device), farther=self.farther.to(device)
        )


def make_lesson(examples: Sequence[Example], vocabulary: Vocabulary) -> Lesson:
    """Turn examples into tensors."""
    batch = make_batch([request for example in examples for request in example.requests()], vocabulary)
    column = {token: number for number, token in enumerate(batch.asked.candidate_tokens)}
    nearer: list[int] = []
    farther: list[int] = []
    row = 0
    for example in examples:
        starts = [(row + number) * len(column) for number in range(len(example.targets))]
        columns = [[column[token] for token in target.candidates] for target in example.targets]
        for near, far in compare(example):
            nearer.append(starts[near.target] + columns[near.target][near.candidate])
            farther.append(starts[far.target] + columns[far.target][far.candidate])
        row += len(example.targets)
    return Lesson(
        batch=batch,
        nearer=torch.tensor(nearer, dtype=torch.long),
        farther=torch.tensor(farther, dtype=torch.long),
        examples=len(examples),
        characters=sum(example.input.length for example in examples),
    )


def rate_at(step: int, *, steps: int) -> float:
    """Return the share of the learning rate at this step: up in the first tenth, then down along a cosine."""
    up = max(1, round(steps / 10))
    if step < up:
        return (step + 1) / up
    return (1 + math.cos(math.pi * (step - up) / max(1, steps - up))) / 2


@dataclass(kw_only=True, eq=False)
class Training:
    """Trains a model in place. Holds everything that changes along the way, so that it can be saved and loaded."""

    model: CasprModel
    examples: Sequence[Example]
    vocabulary: Vocabulary
    objective: Objective
    course: Course
    rules: Sequence[StopRule]
    settings: FitSettings
    in_round: InRound | None = None  # other examples in every round, at the same positions. None: always the same
    known: int | None = None  # how many symbols are not new, for `FitSettings.symbols`. None: all that are there now

    def __post_init__(self) -> None:
        """Move the model to the graphics card if there is one, and start from nothing."""
        card = torch.cuda.is_available()
        self.reason: StopReason | None = None
        self.progress = Progress()
        self.rounds = 0  # that are finished
        self._device = torch.device("cuda" if card else "cpu")
        self.model.to(self._device)
        self._optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.settings.learning_rate, weight_decay=self.settings.weight_decay
        )
        # Half precision saves memory on a graphics card. Its small gradients would become zero without scaling
        self._half = torch.autocast(self._device.type, dtype=torch.float16, enabled=card)
        self._scaler = torch.GradScaler(self._device.type, enabled=card)
        self._started = time.monotonic()
        self._hours_before = 0.0  # in earlier parts of the same run
        self._find_known()
        # To put back what may not change
        self._before = [table.weight[: self.known].detach().clone() for table in self._tables()]
        self._example: Callable[[int], Example] = self.examples.__getitem__  # in this round
        self._met: set[int] = set()  # the examples whose symbols are all in the vocabulary
        self._suspects: Sequence[int] = ()  # the examples that gave loss at the last check, to be checked first

    def run(
        self, *, on_round: OnRound = lambda _: None, checkpoint: Path | None = None, save_every: int = 1
    ) -> Outcome:
        """Train until a rule applies, or until the last round.

        `on_round` is called after every round, with its number, counting from 1. With a checkpoint, everything is
        saved there every `save_every` rounds, and if the file is there already, training goes on from it.
        """
        if checkpoint is not None and checkpoint.exists():
            self.load(checkpoint)
        while self.reason is None and self.rounds < self.settings.rounds:
            self.do_round()
            on_round(self.rounds)
            if checkpoint is not None and self.rounds % save_every == 0:
                self.save(checkpoint)
        return Outcome(reason=self.reason or "rounds", progress=self.progress)

    def do_round(self) -> None:
        """Train on what the course plans, until a rule applies. Then show the course the answers it asks for."""
        plan = self.course.plan(self.rounds)
        if self.in_round is not None:
            self._example = self.in_round(self.rounds)
            self._met.clear()
        # Every round has its own seed, so that going on after a break gives the same numbers as not stopping
        torch.manual_seed(self.settings.seed * 1_000_003 + self.rounds)
        self.model.train()
        for positions in plan:
            self._step(self._lesson(positions))
            if self.settings.symbols != "none":
                self._meet(positions)
                self._average()
            self.reason = first_reason(self.rules, self.progress)
            if self.reason is not None:
                break
        else:
            # With other examples in every round, there is always something left to learn
            self.progress = replace(self.progress, loss_left=self.in_round is not None or self._loss_left())
            self.reason = first_reason(self.rules, self.progress)
        # Always the same ones, because the course looks at which answers change
        watched = [self.examples[position].requests() for position in self.course.watched]
        given = iter(
            Predictor(model=self.model, vocabulary=self.vocabulary).predict_all([one for own in watched for one in own])
        )
        self.course.observe([" ".join(str(next(given).answer) for _ in own) for own in watched])
        self.rounds += 1

    def save(self, checkpoint: Path) -> None:
        """Write next to the old file first, so that breaking off halfway leaves the old one whole."""
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        unfinished = checkpoint.with_suffix(".unfinished")
        state = {
            "symbols": [(symbol.key, symbol.name) for symbol in self.vocabulary],
            "model": self.model.state_dict(),
            "optimizer": self._optimizer.state_dict(),
            "scaler": self._scaler.state_dict(),
            "course": self.course.state(),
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
        self._add(Symbol(key, name) for key, name in state["symbols"])
        self.model.load_state_dict(state["model"])
        self._optimizer.load_state_dict(state["optimizer"])
        self._scaler.load_state_dict(state["scaler"])
        self.course.restore(state["course"])
        self.progress = Progress(**state["progress"])
        self.reason = state["reason"]
        self.rounds = state["rounds"]
        self._suspects = state["suspects"]
        self._hours_before = self.progress.hours

    def _lesson(self, positions: Sequence[int]) -> Lesson:
        return make_lesson([self._example(position) for position in positions], self.vocabulary).to(self._device)

    def _step(self, lesson: Lesson) -> None:
        settings, progress = self.settings, self.progress
        share = rate_at(progress.steps, steps=settings.rounds * self.course.steps)
        for group in self._optimizer.param_groups:
            group["lr"] = settings.learning_rate * share
        self._optimizer.zero_grad()
        with self._half:
            # Every comparison that doesn't hold counts fully, however many an example has. Only the batch is averaged
            loss = self._costs(lesson).sum() / lesson.examples
        self._scaler.scale(loss).backward()
        self._scaler.unscale_(self._optimizer)  # before clipping, which looks at the real size
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), settings.clip)
        self._scaler.step(self._optimizer)
        self._scaler.update()
        self._put_back()
        self.progress = replace(
            progress,
            steps=progress.steps + 1,
            examples=progress.examples + lesson.examples,
            characters=progress.characters + lesson.characters,
            hours=self._hours_before + (time.monotonic() - self._started) / 3600,
        )

    def _costs(self, lesson: Lesson) -> Tensor:
        """Return what every comparison costs."""
        distances = self.model(lesson.batch).flatten()
        return self.objective(distances[lesson.nearer], distances[lesson.farther])

    def _put_back(self) -> None:
        """Undo what the step did to symbols that may not learn. Also weight decay would change them."""
        if self.settings.symbols != "all":
            with torch.no_grad():
                for table, before in zip(self._tables(), self._before, strict=True):
                    table.weight[: len(before)] = before

    def _meet(self, positions: Sequence[int]) -> None:
        """Give what was new in these examples a place of its own. They were just trained on, as unknown."""
        new = [position for position in positions if position not in self._met]
        self._met.update(new)
        self._add(symbols_of(token for position in new for token in self._example(position).tokens()))

    def _add(self, symbols: Iterable[Symbol]) -> None:
        """Give every new symbol a row that starts with the vector it had as an unknown one."""
        numbers = self.vocabulary.add(symbols)
        if not numbers:
            return
        rows = [number % ROWS for number in numbers]
        for table in self._tables():
            old = table.weight
            table.add_copies(numbers)
            for group in self._optimizer.param_groups:
                group["params"] = [table.weight if known is old else known for known in group["params"]]
            remembered = self._optimizer.state.pop(old, {})
            self._optimizer.state[table.weight] = {
                name: torch.cat([kept, kept[rows]]) if kept.shape == old.shape else kept
                for name, kept in remembered.items()
            }
        self._find_known()

    def _find_known(self) -> None:
        """Write down which rows belong to the same key. This only changes when a symbol is added."""
        pairs = torch.tensor(list(self.vocabulary.unknown_rows().items()), dtype=torch.long, device=self._device)
        self._known, self._unknown = pairs.reshape(-1, 2).unbind(dim=1)

    def _average(self) -> None:
        """Let what is unknown under a key be the average of what is known under it."""
        for table in self._tables():
            table.set_averages(self._known, self._unknown)

    def _tables(self) -> list[SymbolTable]:
        return [module for module in self.model.modules() if isinstance(module, SymbolTable)]

    def _loss_left(self) -> bool:
        """Look until one batch gives loss, beginning with the one that did last time."""
        self.model.eval()
        with torch.no_grad():
            for positions in (self._suspects, *self.course.everything()):
                if positions:
                    lesson = self._lesson(positions)
                    if self._costs(lesson).any():
                        self._suspects = positions
                        break
            else:
                self._suspects = ()
        self.model.train()
        return bool(self._suspects)
