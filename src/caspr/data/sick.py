"""Says what the fields of SICK mean, in English and in Dutch.

Spec: specs/data/sick.md
"""

from collections.abc import Callable, Mapping
from pathlib import Path

from caspr.data.adapters import Adapter, Constant, Corpus, Take, TakeSegment
from caspr.data.records import LANGUAGES, Choice, Language
from caspr.data.sources import table_source

COLUMNS: Mapping[Language, tuple[str, str]] = {
    "en": ("sentence_A_original", "sentence_B_original"),
    "nl": ("sentence_A", "sentence_B"),
}
ANSWERS = {"ENTAILMENT": "entailment", "NEUTRAL": "neutral", "CONTRADICTION": "contradiction"}


def sick(path: Callable[[], Path], *, language: Language) -> Corpus:
    """The pairs in one language. The records and their splits are the same in both, because all texts count.

    `path` is only called when the pairs are read, because it can download the file.
    """
    if language not in COLUMNS:
        msg = f"SICK is read in {' and '.join(COLUMNS)}, not in {language}"
        raise ValueError(msg)
    premise, hypothesis = COLUMNS[language]
    return Corpus(
        name="sick",
        open=lambda: table_source(path(), delimiter="\t", quotes=False),
        adapter=Adapter(
            name="pair_ID",
            segments=(TakeSegment(key=premise, into="premise"), TakeSegment(key=hypothesis, into="hypothesis")),
            labels=(
                Take(key="entailment_label", into="entailment", values=ANSWERS),
                Constant(into="language", answer=Choice(LANGUAGES[language])),
            ),
            belongs_with=tuple(column for columns in COLUMNS.values() for column in columns),
            clean=lambda text: text.strip().lower(),
        ),
    )
