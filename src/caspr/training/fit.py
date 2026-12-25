"""Trains a model until a rule ends it.

Spec: specs/training/fit.md
"""

import logging
import math
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol, override

import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from torch import Tensor
from torch.utils.data import DataLoader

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
    training = _Training(model, examples, vocabulary, objective, course, rules, settings, on_round)
    logging.getLogger("lightning.pytorch").setLevel(logging.WARNING)  # no tips and announcements
    trainer = Trainer(
        max_epochs=settings.rounds,
        reload_dataloaders_every_n_epochs=1,
        gradient_clip_val=settings.clip,
        precision="16-mixed" if torch.cuda.is_available() else "32-true",
        devices=1,
        logger=False,
        enable_checkpointing=checkpoint is not None,
        callbacks=[] if checkpoint is None else [_after_every_round(checkpoint)],
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    with warnings.catch_warnings():
        # Making tensors is a small part of the work, and more processes would make runs harder to repeat
        warnings.filterwarnings("ignore", message=".*does not have many workers.*")
        # Lightning 2.6.6 still uses something that PyTorch 2.16 wants to remove
        warnings.filterwarnings("ignore", message=".*LeafSpec.*", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*Checkpoint directory .* exists and is not empty.*")
        trainer.fit(training, ckpt_path=checkpoint if checkpoint is not None and checkpoint.exists() else None)
    return Outcome(reason=training.reason or "rounds", progress=training.progress)


def rate_at(step: int, *, steps: int) -> float:
    """Return the share of the learning rate at this step: up in the first tenth, then down along a cosine."""
    up = max(1, round(steps / 10))
    if step < up:
        return (step + 1) / up
    return (1 + math.cos(math.pi * (step - up) / max(1, steps - up))) / 2


def _after_every_round(checkpoint: Path) -> ModelCheckpoint:
    return ModelCheckpoint(
        dirpath=checkpoint.parent,
        filename=checkpoint.stem,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
        enable_version_counter=False,  # overwrite the one of the round before
    )


class _Training(LightningModule):
    def __init__(  # noqa: PLR0913, PLR0917, only called by the function above
        self,
        model: CasprModel,
        examples: Sequence[Example],
        vocabulary: Vocabulary,
        objective: Objective,
        course: Course,
        rules: Sequence[StopRule],
        settings: FitSettings,
        on_round: OnRound,
    ) -> None:
        super().__init__()
        self.model = model
        self.reason: StopReason | None = None
        self.progress = Progress()
        self._examples = examples
        self._vocabulary = vocabulary
        self._objective = objective
        self._course = course
        self._rules = rules
        self._settings = settings
        self._on_round = on_round
        self._started = time.monotonic()
        self._hours_before = 0.0  # in earlier parts of the same run
        self._memory = course.state()  # of the course, after the last round
        self._suspects: Sequence[int] = ()  # the examples that gave loss at the last check, to be checked first

    @override
    def train_dataloader(self) -> DataLoader[Example]:
        # When a run goes on, Lightning first asks for the round that was already done. That may not leave a trace
        self._course.restore(self._memory)
        return DataLoader(
            self._examples,  # type: ignore[arg-type]  # a list is fine, but PyTorch asks for its own class
            batch_sampler=[list(batch) for batch in self._course.plan(self.current_epoch)],
            collate_fn=lambda examples: make_lesson(examples, self._vocabulary),
            generator=torch.Generator().manual_seed(0),  # so that loading takes no numbers from the model
        )

    @override
    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        settings = self._settings
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        steps = settings.rounds * self._course.steps
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: rate_at(step, steps=steps))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": schedule, "interval": "step"}}

    @override
    def transfer_batch_to_device(self, batch: Lesson, device: torch.device, dataloader_idx: int) -> Lesson:
        return batch.to(device)

    @override
    def on_train_epoch_start(self) -> None:
        torch.manual_seed(self._settings.seed * 1_000_003 + self.current_epoch)

    @override
    def training_step(self, lesson: Lesson) -> Tensor:
        return self._objective(self.model(lesson.batch), lesson.answers).mean()

    @override
    def on_train_batch_end(self, outputs: object, batch: Lesson, batch_idx: int) -> None:
        self.progress = replace(
            self.progress,
            steps=self.progress.steps + 1,
            examples=self.progress.examples + len(batch.answers),
            characters=self.progress.characters + batch.characters,
            hours=self._hours_before + (time.monotonic() - self._started) / 3600,
        )
        self._stop_if_needed()

    @override
    def on_train_epoch_end(self) -> None:
        if self.reason is None:
            self.progress = replace(self.progress, loss_left=self._loss_left())
            self._stop_if_needed()
        watched = [self._examples[position].request for position in self._course.watched]
        given = Predictor(model=self.model, vocabulary=self._vocabulary).predict_all(watched)
        self._course.observe([str(prediction.answer) for prediction in given])
        self._memory = self._course.state()
        self._on_round(self.current_epoch + 1)

    @override
    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["caspr"] = {
            "progress": asdict(self.progress),
            "reason": self.reason,
            "suspects": list(self._suspects),
            "course": self._memory,
        }

    @override
    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        saved = checkpoint["caspr"]
        self.progress = Progress(**saved["progress"])
        self.reason = saved["reason"]
        self._suspects = saved["suspects"]
        self._hours_before = self.progress.hours
        self._memory = saved["course"]

    @override
    def on_fit_start(self) -> None:
        self.trainer.should_stop = self.reason is not None  # a run that had already ended doesn't go on

    def _stop_if_needed(self) -> None:
        self.reason = first_reason(self._rules, self.progress)
        self.trainer.should_stop = self.reason is not None

    def _loss_left(self) -> bool:
        """Look until one batch gives loss, beginning with the one that did last time."""
        self.model.eval()
        with torch.no_grad():
            for positions in (self._suspects, *self._course.everything()):
                if positions:
                    lesson = make_lesson([self._examples[position] for position in positions], self._vocabulary)
                    lesson = lesson.to(self.device)
                    if self._objective(self.model(lesson.batch), lesson.answers).any():
                        self._suspects = positions
                        break
            else:
                self._suspects = ()
        self.model.train()
        return bool(self._suspects)
