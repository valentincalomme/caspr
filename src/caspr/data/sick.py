"""Reads SICK, in English and in Dutch.

Spec: specs/data/sick.md
"""

import csv
from collections.abc import Mapping
from pathlib import Path

from caspr.core.tokens import Token
from caspr.data.entailment import CONTRADICTION, ENTAILMENT, NEUTRAL
from caspr.data.pairs import Dataset, Dropped, Language, Origin, Pair
from caspr.data.splits import Split, SplitPlan, split_by_text

COLUMNS: Mapping[Language, tuple[str, str]] = {
    "en": ("sentence_A_original", "sentence_B_original"),
    "nl": ("sentence_A", "sentence_B"),
}
ANSWERS: Mapping[str, Token] = {"ENTAILMENT": ENTAILMENT, "NEUTRAL": NEUTRAL, "CONTRADICTION": CONTRADICTION}

NEGATIONS: Mapping[Language, frozenset[str]] = {
    "en": frozenset({"no", "not", "nobody", "nothing", "none", "without", "n't", "isn't"}),
    "nl": frozenset({"geen", "niet", "niemand", "niets", "zonder"}),
}


def read_sick(path: Path, *, language: Language, split: SplitPlan) -> Dataset:
    """Read the pairs in one language that the plan takes. They are the same ones in all languages."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE))
    splits = split_by_text([_all_texts(row) for row in rows], [row["entailment_label"] for row in rows], split)
    read = [
        _read_row(row, line=line, split=own, language=language)
        for line, (row, own) in enumerate(zip(rows, splits, strict=True), start=2)
        if own is not None
    ]
    return Dataset(
        pairs=tuple(item for item in read if isinstance(item, Pair)),
        dropped=tuple(item for item in read if isinstance(item, Dropped)),
    )


def _texts(row: Mapping[str, str], language: Language) -> tuple[str, str]:
    first, second = COLUMNS[language]
    return row[first].strip().lower(), row[second].strip().lower()


def _all_texts(row: Mapping[str, str]) -> set[str]:
    return {text for language in COLUMNS for text in _texts(row, language) if text}


def _read_row(row: Mapping[str, str], *, line: int, split: Split, language: Language) -> Pair | Dropped:
    origin = Origin(source="sick", item=row["pair_ID"], line=line, language=language)
    premise, hypothesis = _texts(row, language)
    answer = ANSWERS.get(row["entailment_label"])
    if answer is None:
        return Dropped(origin=origin, reason="unknown label")
    if not premise or not hypothesis:
        return Dropped(origin=origin, reason="empty text")
    return Pair(origin=origin, split=split, premise=premise, hypothesis=hypothesis, answer=answer)
