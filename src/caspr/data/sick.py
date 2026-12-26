"""Reads SICK, in English and in Dutch.

Spec: specs/data/sick.md
"""

import csv
from collections.abc import Mapping
from pathlib import Path

from caspr.core.tokens import Token
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, HYPOTHESIS, NEUTRAL, PREMISE
from caspr.data.items import Dataset, Dropped, DropReason, Item, Label, Language, Origin, divide
from caspr.data.segments import Segment
from caspr.data.splits import SplitPlan

COLUMNS: Mapping[Language, tuple[str, str]] = {
    "en": ("sentence_A_original", "sentence_B_original"),
    "nl": ("sentence_A", "sentence_B"),
}
ANSWERS: Mapping[str, Token] = {"ENTAILMENT": ENTAILMENT, "NEUTRAL": NEUTRAL, "CONTRADICTION": CONTRADICTION}


def read_sick(path: Path, *, language: Language, split: SplitPlan) -> Dataset:
    """Read the pairs in one language. The items and their splits are the same in all languages."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE))
    read = [_read_row(row, line=line, language=language) for line, row in enumerate(rows, start=2)]
    items = [one for one in read if isinstance(one, Item)]
    return divide(items, split, dropped=[one for one in read if isinstance(one, Dropped)])


def _texts(row: Mapping[str, str], language: Language) -> tuple[str, str]:
    first, second = COLUMNS[language]
    return row[first].strip().lower(), row[second].strip().lower()


def _read_row(row: Mapping[str, str], *, line: int, language: Language) -> Item | Dropped:
    origin = Origin(source="sick", item=row["pair_ID"], line=line, language=language)
    everywhere = {text for one in COLUMNS for text in _texts(row, one)}
    answer = ANSWERS.get(row["entailment_label"])
    if answer is None or "" in everywhere:
        reason: DropReason = "unknown label" if answer is None else "empty text"
        return Dropped(origin=origin, reason=reason)
    premise, hypothesis = _texts(row, language)
    return Item(
        origin=origin,
        segments=(Segment(token=PREMISE, text=premise), Segment(token=HYPOTHESIS, text=hypothesis)),
        labels=(Label(field="entailment", value=answer),),
        belongs_with=frozenset(everywhere),
    )
