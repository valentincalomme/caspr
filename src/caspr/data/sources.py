"""Where raw records come from. A source knows a file format, and not what the fields mean.

Spec: specs/data/pipeline.md
"""

import csv
import gzip
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from pyarrow import parquet  # type: ignore[import-untyped]

type Raw = Mapping[str, object]


@dataclass(frozen=True, kw_only=True)
class Polled[T]:
    """What a source has now, and where to go on."""

    records: tuple[T, ...]
    cursor: str | None = None  # None: going on from here is not possible
    exhausted: bool = False  # only true if nothing will ever follow


class Source[T](Protocol):
    """Gives raw records on request. It never waits: nothing right now is an empty answer that is not exhausted."""

    def poll(self, *, at_most: int, cursor: str | None = None) -> Polled[T]:
        """Return the next records, from the cursor on."""


@runtime_checkable
class Sized(Protocol):
    """A source that knows how many records it has, and so ends."""

    def __len__(self) -> int:
        """Return how many records there are."""


class ListSource[T]:
    """Records in memory. Every one has a position."""

    def __init__(self, records: Sequence[T]) -> None:
        """Keep them in this order."""
        self._records = tuple(records)

    def __len__(self) -> int:
        """Return how many records there are."""
        return len(self._records)

    def __getitem__(self, position: int) -> T:
        """Return the record at a position, to look up where an example comes from."""
        return self._records[position]

    def poll(self, *, at_most: int, cursor: str | None = None) -> Polled[T]:
        """Return the next records."""
        start = int(cursor or 0)
        stop = min(start + at_most, len(self))
        return Polled(records=self._records[start:stop], cursor=str(stop), exhausted=stop == len(self))


def table_source(path: Path, *, delimiter: str = ",", quotes: bool = True) -> ListSource[Raw]:
    """Read a table with a header, such as csv or tsv. Without quotes, they are part of the text."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file, delimiter=delimiter, quoting=csv.QUOTE_MINIMAL if quotes else csv.QUOTE_NONE)
        return ListSource(list(rows))


def lines_source(path: Path) -> ListSource[Raw]:
    """Read a file with a JSON object on every line, also if it is compressed with gzip. Empty lines are skipped."""
    content = path.read_bytes()
    if path.suffix == ".gz":
        content = gzip.decompress(content)
    records = []
    for number, line in enumerate(content.decode("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            msg = f"line {number} of {path} is not an object: {line[:50]}"
            raise ValueError(msg)  # noqa: TRY004, the file is wrong and not the call
        records.append(record)
    return ListSource(records)


def parquet_source(path: Path) -> ListSource[Raw]:
    """Read a table in the format that most datasets on Hugging Face have."""
    return ListSource(parquet.read_table(path).to_pylist())


def collect[T](source: Source[T], *, at_most: int | None = None) -> list[T]:
    """Take records until there are no more now, or until there are this many.

    A source that doesn't know its size can go on forever, so it needs a number.
    """
    if at_most is None and not isinstance(source, Sized):
        msg = "this source doesn't know how many records it has, so say how many to take at most"
        raise ValueError(msg)
    found: list[T] = []
    cursor: str | None = None
    while at_most is None or len(found) < at_most:
        wanted = 1000 if at_most is None else min(1000, at_most - len(found))
        polled = source.poll(at_most=wanted, cursor=cursor)
        found += polled.records
        cursor = polled.cursor
        if polled.exhausted or not polled.records or cursor is None:
            break
    return found
