"""Says what the fields of MultiNERD mean: names of people, places, animals, diseases and more in a sentence.

Spec: specs/data/entities.md
"""

from collections.abc import Iterator

from caspr.data.adapters import Adapter, Corpus, Derive, TakeSegment, written_in
from caspr.data.manifest import Files
from caspr.data.records import At, Choice, Language
from caspr.data.sources import ListSource, Raw, lines_source

NAMED: tuple[Language, ...] = ("en", "nl", "fr", "de", "es", "zh")
KINDS = (  # in the order of their numbers: 1 begins a person, 2 goes on with it, 3 begins an organization
    "person",
    "organization",
    "location",
    "animal",
    "biological_entity",
    "celestial_body",
    "disease",
    "event",
    "food",
    "instrument",
    "media",
    "mythical_entity",
    "plant",
    "time",
    "vehicle",
)


def multinerd(file: Files, *, language: Language) -> Corpus:
    """Sentences in one language, with every entity in them."""
    names = [f"multinerd/{part}/{part}_{language}.jsonl" for part in ("val", "test")]
    between = "" if language == "zh" else " "
    return Corpus(
        name="multinerd",
        open=lambda: ListSource([_joined(line, between) for name in names for line in _lines(file, name)]),
        adapter=Adapter(
            segments=(TakeSegment(key="text", into="text"),),
            labels=(Derive(into="entity", function=_entities), written_in(language)),
            clean=lambda text: text,  # the places are already counted
        ),
    )


def _lines(file: Files, name: str) -> Iterator[Raw]:
    source = lines_source(file(name))
    yield from (source[position] for position in range(len(source)))


def _joined(line: Raw, between: str) -> Raw:
    """Make a text of the words, and find where the entities are."""
    words, numbers = line["tokens"], line["ner_tags"]
    if not isinstance(words, list) or not isinstance(numbers, list):
        msg = f"a line of MultiNERD needs words and their numbers, got {line}"
        raise ValueError(msg)  # noqa: TRY004, the file is wrong and not the call
    entities: list[tuple[str, int, int]] = []
    text = ""
    for word, number in zip(words, numbers, strict=True):
        start = len(text) + (len(between) if text else 0)
        text = f"{text}{between if text else ''}{word}"
        if number:
            kind = KINDS[(number - 1) // 2]
            begins = number % 2 == 1 or not entities or entities[-1][0] != kind
            entities.append((kind, start if begins else entities.pop()[1], len(text)))
    return {"text": text, "entities": entities}


def _entities(raw: Raw) -> Iterator[tuple[Choice, At]]:
    found = raw["entities"]
    for kind, start, end in found if isinstance(found, list) else ():
        yield Choice(kind), At(0, start, end)
