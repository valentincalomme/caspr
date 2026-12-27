"""Says what the fields of XNLI and Breaking NLI mean, about whether one sentence follows from another.

Spec: specs/data/inference.md
"""

import json
import zipfile
from collections.abc import Mapping
from pathlib import Path

from caspr.data.adapters import Adapter, Corpus, Take, TakeSegment, written_in
from caspr.data.manifest import Files
from caspr.data.records import Language
from caspr.data.sources import ListSource, Raw, parquet_source

TRANSLATED: tuple[Language, ...] = ("en", "fr", "de", "es", "zh", "ar", "hi")
PARTS = ("test", "validation")  # the training part is in English only, or translated by a machine
NUMBERED = {"0": "entailment", "1": "neutral", "2": "contradiction"}
NAMED = {name: name for name in NUMBERED.values()}
IN_ARCHIVE = "data/dataset.jsonl"


def xnli(file: Files, *, language: Language) -> Corpus:
    """The pairs in one language. The records and their splits are the same in all, because all texts count."""
    return Corpus(
        name="xnli",
        open=lambda: ListSource(_translated(file, language)),
        adapter=_pairs(
            Take(key="label", into="entailment", values=NUMBERED),
            language=language,
            belongs_with=tuple(f"{kind} {one}" for one in TRANSLATED for kind in ("premise", "hypothesis")),
        ),
    )


def breaking_nli(file: Files, *, language: Language) -> Corpus:
    """Pairs that differ in one word, with the kind of that word. In English."""
    return Corpus(
        name="breaking_nli",
        open=lambda: ListSource(_archived(file("breaking_nli"))),
        adapter=_pairs(
            Take(key="gold_label", into="entailment", values=NAMED),
            Take(key="category", into="category"),
            language=language,
        ),
    )


def _pairs(*labels: Take, language: Language, belongs_with: tuple[str, ...] = ()) -> Adapter:
    return Adapter(
        segments=(TakeSegment(key="premise", into="premise"), TakeSegment(key="hypothesis", into="hypothesis")),
        labels=(*labels, written_in(language)),
        belongs_with=belongs_with,
    )


def _translated(file: Files, language: Language) -> list[Raw]:
    """Read every language. A pair is on the same line in all of them."""
    found: list[Raw] = []
    for part in PARTS:
        lines = {one: _lines(file(f"xnli/{one}/{part}-00000-of-00001.parquet")) for one in TRANSLATED}
        for same in zip(*lines.values(), strict=True):
            pair: dict[str, object] = dict(same[TRANSLATED.index(language)])
            for one, translated in zip(TRANSLATED, same, strict=True):
                if translated["label"] != pair["label"]:
                    msg = f"the lines of XNLI in {one} and {language} are about other pairs"
                    raise ValueError(msg)
                pair |= {f"{kind} {one}": translated[kind] for kind in ("premise", "hypothesis")}
            found.append(pair)
    return found


def _lines(path: Path) -> list[Mapping[str, object]]:
    source = parquet_source(path)
    return [source[position] for position in range(len(source))]


def _archived(path: Path) -> list[Raw]:
    with zipfile.ZipFile(path) as archive:
        lines = archive.read(IN_ARCHIVE).decode("utf-8").splitlines()
    pairs = [json.loads(line) for line in lines if line]
    return [{**pair, "premise": pair["sentence1"], "hypothesis": pair["sentence2"]} for pair in pairs]
