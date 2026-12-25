"""Reads SICK, in English and in Dutch.

Spec: specs/data/sick.md
"""

import csv
from collections.abc import Mapping
from pathlib import Path

from caspr.core.tokens import Token
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, NEUTRAL
from caspr.data.pairs import Dataset, Dropped, Language, Origin, Pair, Split

COLUMNS: Mapping[Language, tuple[str, str]] = {
    "en": ("sentence_A_original", "sentence_B_original"),
    "nl": ("sentence_A", "sentence_B"),
}
SPLITS: Mapping[str, Split] = {"TRAIN": "train", "TRIAL": "dev", "TEST": "test"}
ANSWERS: Mapping[str, Token] = {"ENTAILMENT": ENTAILMENT, "NEUTRAL": NEUTRAL, "CONTRADICTION": CONTRADICTION}

NEGATIONS: Mapping[Language, frozenset[str]] = {
    "en": frozenset({"no", "not", "nobody", "nothing", "none", "without", "n't", "isn't"}),
    "nl": frozenset({"geen", "niet", "niemand", "niets", "zonder"}),
}


def read_sick(path: Path, *, language: Language) -> Dataset:
    """Read all pairs in one language."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        read = [_read_row(row, line=line, language=language) for line, row in enumerate(rows, start=2)]
    return Dataset(
        pairs=tuple(item for item in read if isinstance(item, Pair)),
        dropped=tuple(item for item in read if isinstance(item, Dropped)),
    )


def _read_row(row: Mapping[str, str], *, line: int, language: Language) -> Pair | Dropped:
    origin = Origin(source="sick", item=row["pair_ID"], line=line, language=language)
    premise, hypothesis = (row[column].strip().lower() for column in COLUMNS[language])
    answer = ANSWERS.get(row["entailment_label"])
    if answer is None:
        return Dropped(origin=origin, reason="unknown label")
    if not premise or not hypothesis:
        return Dropped(origin=origin, reason="empty text")
    split = SPLITS[row["SemEval_set"]]
    return Pair(origin=origin, split=split, premise=premise, hypothesis=hypothesis, answer=answer)
