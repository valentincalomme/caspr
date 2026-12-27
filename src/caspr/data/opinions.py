"""Says what the fields of four datasets mean in which people judged a text: sentiment, irony and toxicity.

Spec: specs/data/opinions.md
"""

import re
from collections import Counter, defaultdict
from collections.abc import Mapping

from caspr.data.adapters import Adapter, Corpus, Take, TakeSegment, written_in
from caspr.data.manifest import Files
from caspr.data.records import Language
from caspr.data.sources import ListSource, Raw, lines_source, parquet_source, table_source

TWEETS: Mapping[Language, str] = {
    "en": "english",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "ar": "arabic",
    "hi": "hindi",
}
IRONIC: tuple[Language, ...] = ("en", "nl", "fr", "de", "es", "ar", "hi")
TOXIC: tuple[Language, ...] = ("en", "fr", "de", "es", "zh", "ja", "ar", "hi")
YES_OR_NO = {"0": "no", "1": "yes"}
ESCAPED = re.compile(r"\\u([0-9a-fA-F]{4})")  # as in "don\u2019t", in the English tweets


def dbrd(file: Files, *, language: Language) -> Corpus:
    """Reviews of books in Dutch, positive or negative."""
    names = [f"dbrd/{part}-00000-of-00001.parquet" for part in ("train", "test")]
    return Corpus(
        name="dbrd",
        open=lambda: ListSource([line for name in names for line in _all(parquet_source(file(name)))]),
        adapter=_one_text(
            Take(key="label", into="sentiment", values={"0": "negative", "1": "positive"}), language=language
        ),
    )


def tweets(file: Files, *, language: Language) -> Corpus:
    """Tweets in one language, negative, neutral or positive."""
    names = [f"tweets/{TWEETS[language]}/{part}.jsonl" for part in ("train", "validation", "test")]
    return Corpus(
        name="tweets",
        open=lambda: ListSource([line for name in names for line in _all(lines_source(file(name)))]),
        adapter=_one_text(
            Take(key="label", into="sentiment", values={"0": "negative", "1": "neutral", "2": "positive"}),
            language=language,
        ),
    )


def multipico(file: Files, *, language: Language) -> Corpus:
    """A post and a reply to it, and whether most of the people who read it found the reply ironic."""
    return Corpus(
        name="multipico",
        open=lambda: ListSource(_votes(table_source(file("multipico")), language)),
        adapter=Adapter(
            segments=(TakeSegment(key="post", into="post"), TakeSegment(key="reply", into="reply")),
            labels=(Take(key="majority", into="irony", values=YES_OR_NO), written_in(language)),
        ),
    )


def toxicity(file: Files, *, language: Language) -> Corpus:
    """Messages in one language, toxic or not."""
    name = f"textdetox/{language}-00000-of-00001.parquet"
    return Corpus(
        name="textdetox",
        open=lambda: parquet_source(file(name)),
        adapter=_one_text(Take(key="toxic", into="toxicity", values=YES_OR_NO), language=language),
    )


def _one_text(label: Take, *, language: Language) -> Adapter:
    return Adapter(
        segments=(TakeSegment(key="text", into="text"),), labels=(label, written_in(language)), clean=_unescaped
    )


def _unescaped(text: str) -> str:
    return ESCAPED.sub(lambda found: chr(int(found[1], 16)), text).strip()


def _all(source: ListSource[Raw]) -> list[Raw]:
    return [source[position] for position in range(len(source))]


def _votes(source: ListSource[Raw], language: Language) -> list[Raw]:
    """Put the judgments of one reply together. Without a majority, it stays empty."""
    votes: defaultdict[tuple[object, object], Counter[str]] = defaultdict(Counter)
    for line in _all(source):
        if line["language"] == language:
            votes[line["post"], line["reply"]][str(line["label"])] += 1
    found: list[Raw] = []
    for (post, reply), counted in votes.items():
        (first, most), *others = counted.most_common()
        tie = any(count == most for _, count in others)
        found.append({"post": post, "reply": reply, "majority": None if tie else first})
    return found
