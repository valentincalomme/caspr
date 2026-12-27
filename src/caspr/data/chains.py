"""One dataset prepared for what is asked about it. A chain is what a sampler schedules.

Spec: specs/data/pipeline.md
"""

from collections.abc import Sequence
from dataclasses import dataclass

from caspr.core.requests import Example
from caspr.data.adapters import refuse_missing
from caspr.data.prepare import each_text
from caspr.data.records import Dataset, Record
from caspr.data.splits import Split
from caspr.data.tasks import Annotator, RenewedExamples, Spaces, make_examples


@dataclass(frozen=True, kw_only=True)
class Chain:
    """A dataset and an annotator. With `alone`, every text is used once and by itself, also if it is one of a pair."""

    name: str
    data: Dataset
    annotator: Annotator
    alone: bool = False

    def __post_init__(self) -> None:
        """Refuse a task about labels that the data doesn't have."""
        refuse_missing(self.annotator.needs, self.data.concepts, name=self.name)

    @property
    def spaces(self) -> Spaces:
        """The values that the data has, for tasks that don't list their candidates.

        For a text that has to be written, those are the characters of all texts like it, and not those of the input.
        """
        tasks = self.annotator.tasks
        written = {one for task in tasks for one in self.data.written(task.concept, task.expects)}
        characters = tuple(sorted(written)) or self.data.characters
        return {task.concept: self.data.values(task.concept) for task in tasks} | {"character": characters}

    def records(self, split: Split) -> list[Record]:
        """Return the records of a split that can be used, before the texts are taken apart."""
        records = self.data.splits[split]
        return list(records) if self.annotator.prepare else self.annotator.usable(records)

    def examples(self, records: Sequence[Record], *, seed: str) -> list[Example]:
        """Make the examples of these records, which have to be of one split."""
        return make_examples(self.annotator, self._texts(records), spaces=self.spaces, seed=seed)

    def renewed(self, records: Sequence[Record], *, seed: str) -> RenewedExamples | None:
        """Make other examples in every round, if they vary."""
        if not self.annotator.varies:
            return None
        return RenewedExamples(self.annotator, self._texts(records), spaces=self.spaces, seed=seed)

    def _texts(self, records: Sequence[Record]) -> Sequence[Record]:
        return each_text(records) if self.alone else records
