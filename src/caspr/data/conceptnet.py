"""Reads from ConceptNet which nouns are translations of each other.

Spec: specs/data/conceptnet.md
"""

import gzip
import hashlib
from collections import defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path


def read_translations(path: Path, *, source: str, target: str) -> Mapping[str, frozenset[str]]:
    """Return the translations of every word, from the archive as it was downloaded.

    Going through all 34 million lines takes a while, so what is found is kept in a small file next to the archive.
    """
    # Another file, other languages or other code never use what was kept before
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]
    kept = path.with_name(f"{path.name}.{source}-{target}.{code}.tsv")
    if not kept.exists():
        lines = sorted({f"{word}\t{translation}\n" for word, translation in _pairs(path, source, target)})
        unfinished = kept.with_suffix(".unfinished")
        unfinished.write_text("".join(lines), encoding="utf-8")
        unfinished.replace(kept)
    found: defaultdict[str, set[str]] = defaultdict(set)
    for line in kept.read_text(encoding="utf-8").splitlines():
        word, translation = line.split("\t")
        found[word].add(translation)
    return {word: frozenset(translations) for word, translations in found.items()}


def _pairs(path: Path, source: str, target: str) -> Iterator[tuple[str, str]]:
    with gzip.open(path, "rb") as file:
        for line in file:
            if b"\t/r/Synonym\t" not in line:
                continue
            _, _, start, end, _ = line.decode().split("\t")
            sides = {_language(start): start, _language(end): end}
            if set(sides) == {source, target} and _may_be_noun(sides[source]) and _may_be_noun(sides[target]):
                yield _text(sides[source]), _text(sides[target])


def _language(node: str) -> str:
    return node.split("/")[2]


def _text(node: str) -> str:
    """Take the word from a node, such as `/c/en/ice_cream/n`."""
    return node.split("/")[3].replace("_", " ")


def _may_be_noun(node: str) -> bool:
    """Leave out what is marked as something else. Many words are not marked at all."""
    return (node.split("/")[4:5] or ["n"]) == ["n"]
