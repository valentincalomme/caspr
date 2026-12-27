"""Says what the fields of SQuAD-NL and XQuAD mean: a question, and a paragraph with the answer in it.

Spec: specs/data/reading.md
"""

import re
from collections.abc import Iterator

from caspr.data.adapters import Adapter, Corpus, Derive, TakeSegment, UnusableError, written_in
from caspr.data.manifest import Files
from caspr.data.records import WORD, At, Choice, Language
from caspr.data.sources import ListSource, Raw, parquet_source

ASKED: tuple[Language, ...] = ("en", "de", "es", "zh", "ar", "hi")
SEGMENTS = (TakeSegment(key="question", into="question"), TakeSegment(key="context", into="paragraph"))
PARAGRAPH = 1


def squad_nl(file: Files, *, language: Language) -> Corpus:
    """Questions in Dutch, translated by a machine. Many have no answer in the paragraph."""
    names = [f"squad_nl/{part}-00000-of-00001.parquet" for part in ("train", "dev", "test")]
    return Corpus(
        name="squad_nl",
        open=lambda: ListSource([line for name in names for line in _lines(file, name)]),
        adapter=Adapter(
            name="id",
            segments=SEGMENTS,
            labels=(Derive(into="answer", function=_answer), written_in(language)),
            clean=lambda text: text,  # the places are already counted
        ),
    )


def xquad(file: Files, *, language: Language) -> Corpus:
    """Questions in one language. The splits are the same in all, because all texts count."""
    return Corpus(
        name="xquad",
        open=lambda: ListSource(_translated(file, language)),
        adapter=Adapter(
            name="id",
            segments=SEGMENTS,
            labels=(Derive(into="answer", function=_answer), written_in(language)),
            belongs_with=tuple(f"{key} {one}" for one in ASKED for key in ("question", "context")),
            clean=lambda text: text,
        ),
    )


def _lines(file: Files, name: str) -> list[Raw]:
    source = parquet_source(file(name))
    return [source[position] for position in range(len(source))]


def _translated(file: Files, language: Language) -> list[Raw]:
    lines = {
        one: {line["id"]: line for line in _lines(file, f"xquad/xquad.{one}/validation-00000-of-00001.parquet")}
        for one in ASKED
    }
    return [
        {
            **line,
            **{f"{key} {one}": own[name][key] for one, own in lines.items() for key in ("question", "context")},
        }
        for name, line in lines[language].items()
    ]


def _answer(raw: Raw) -> Iterator[tuple[Choice, At]]:
    """Mark the first answer. It is made longer if it starts or ends within a word, because words are asked about."""
    paragraph, answers = str(raw["context"]), raw["answers"]
    if not isinstance(answers, dict) or not answers["text"]:
        return
    text, start = answers["text"][0], answers["answer_start"][0]
    places = [found.start() for found in re.finditer(re.escape(text), paragraph)]
    if not places:
        reason = "the answer is not in the paragraph"
        raise UnusableError(reason)
    start = min(places, key=lambda place: abs(place - start))  # some places are off by one
    end = start + len(text)
    words = [word.span() for word in WORD.finditer(paragraph) if word.start() < end and word.end() > start]
    yield Choice("yes"), At(PARAGRAPH, min(start, words[0][0]), max(end, words[-1][1]))
