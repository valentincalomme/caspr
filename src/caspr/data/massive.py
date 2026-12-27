"""Says what the fields of MASSIVE mean: requests to a voice assistant, in ten of its languages.

Spec: specs/data/massive.md
"""

import json
import re
import tarfile
from collections.abc import Callable, Iterator, Mapping
from functools import lru_cache
from pathlib import Path

from caspr.core.tokens import Token
from caspr.data.adapters import Adapter, Corpus, Derive, Take, TakeSegment, UnusableError, written_in
from caspr.data.records import LANGUAGES, At, Choice, Language, Text
from caspr.data.sources import ListSource, Raw

LOCALES: Mapping[Language, str] = {
    "en": "en-US",
    "nl": "nl-NL",
    "fr": "fr-FR",
    "de": "de-DE",
    "es": "es-ES",
    "zh": "zh-CN",
    "ja": "ja-JP",
    "ar": "ar-SA",
    "hi": "hi-IN",
    "fi": "fi-FI",
}
SLOT = re.compile(r"\[([^\[\]:]+):([^\[\]]*)\]")  # as in "wake me [date : this week]"


def massive(path: Callable[[], Path], *, language: Language) -> Corpus:
    """The requests in one language. The records and their splits are the same in all, because all texts count.

    `path` is only called when the requests are read, because it can download the file.
    """
    return Corpus(
        name="massive",
        open=lambda: ListSource(_requests(path(), language)),
        adapter=Adapter(
            name="id",
            segments=(TakeSegment(key="utt", into="request"),),
            labels=(
                Take(key="intent", into="intent"),
                Take(key="scenario", into="scenario"),
                Derive(into="slot", function=_slots),
                Derive(into="translation", function=_translations(language)),
                written_in(language),
            ),
            belongs_with=tuple(LOCALES.values()),
            clean=_clean,
        ),
    )


def _clean(text: str) -> str:
    return text.strip().lower()


def _requests(path: Path, language: Language) -> list[Raw]:
    """Return one language, and add the same request in every language, under the name of its locale."""
    lines = _lines(path)
    texts = {locale: {one["id"]: one["utt"] for one in own} for locale, own in lines.items()}
    return [{**one, **{locale: own[one["id"]] for locale, own in texts.items()}} for one in lines[LOCALES[language]]]


@lru_cache(maxsize=1)  # because all languages are in one file, which takes seconds to read
def _lines(path: Path) -> Mapping[str, list[dict[str, object]]]:
    lines: dict[str, list[dict[str, object]]] = {}
    with tarfile.open(path) as archive:
        for member in archive:  # in the order of the file, because going back means reading it again
            locale = Path(member.name).stem
            if locale in LOCALES.values() and (file := archive.extractfile(member)) is not None:
                lines[locale] = [json.loads(line) for line in file.read().decode("utf-8").split("\n") if line]
    if missing := sorted(set(LOCALES.values()) - set(lines)):
        msg = f"{path} has no requests for {', '.join(missing)}"
        raise ValueError(msg)
    return lines


def _translations(own: Language) -> Callable[[Raw], Iterator[tuple[Text, None]]]:
    """Give the request in every other language."""
    others = {locale: frozenset({Token(language=LANGUAGES[one])}) for one, locale in LOCALES.items() if one != own}

    def translations(raw: Raw) -> Iterator[tuple[Text, None]]:
        for locale, properties in others.items():
            yield Text(_clean(str(raw[locale])), properties), None

    return translations


def _slots(raw: Raw) -> Iterator[tuple[Choice, At]]:
    """Find where the slots are in the request. In Chinese and Japanese, the marked text has spaces that it hasn't."""
    text, marked = _clean(str(raw["utt"])), _clean(str(raw["annot_utt"]))
    places = [place for place, character in enumerate(text) if not character.isspace()]
    if "".join(SLOT.sub(lambda found: found[2], marked).split()) != "".join(text.split()):
        reason = "slots of another text"
        raise UnusableError(reason)
    for found in SLOT.finditer(marked):
        before, own = (len("".join(SLOT.sub(lambda one: one[2], part).split())) for part in _parts(marked, found))
        yield Choice(found[1].strip()), At(0, places[before], places[before + own - 1] + 1)


def _parts(marked: str, found: re.Match[str]) -> tuple[str, str]:
    """Return everything before a slot, and what is in it."""
    return marked[: found.start()], found[2]
