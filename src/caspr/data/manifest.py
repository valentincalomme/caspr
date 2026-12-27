"""Downloads the files in the manifest, and checks that they are the right ones."""

import hashlib
import tomllib
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields
from pathlib import Path

type Download = Callable[[str], bytes]
type Files = Callable[[str], Path]  # gives the path of a source by its name, and can download it for that


@dataclass(frozen=True, kw_only=True)
class SourceFile:
    """One file, and where it comes from."""

    address: str
    version: str
    sha256: str
    licence: str
    cite: str


def read_manifest(path: Path) -> Mapping[str, SourceFile]:
    """Read all sources, by name.

    A dataset of several files has a table `files` with their checksums. What stands before a checksum is the end of
    the address, and also of the name, as in `xnli/en/test.parquet`.
    """
    sources = {}
    for name, entry in _files(tomllib.loads(path.read_text(encoding="utf-8"))):
        expected = {field.name for field in fields(SourceFile)}
        if set(entry) != expected or not all(entry.values()):
            msg = f"'{name}' in {path} needs exactly these fields, all filled in: {', '.join(sorted(expected))}"
            raise ValueError(msg)
        sources[name] = SourceFile(**{field: str(value) for field, value in entry.items()})
    return sources


def _files(entries: Mapping[str, dict[str, object]]) -> Iterator[tuple[str, dict[str, object]]]:
    for name, entry in entries.items():
        files = entry.pop("files", None)
        if not isinstance(files, dict):
            yield name, entry
            continue
        for end, sha256 in files.items():
            yield f"{name}/{end}", {**entry, "address": f"{entry.get('address', '')}{end}", "sha256": sha256}


def download(address: str) -> bytes:
    """Get a file over https."""
    if not address.startswith("https://"):
        msg = f"only https is allowed, got '{address}'"
        raise ValueError(msg)
    with urllib.request.urlopen(address) as response:  # noqa: S310, the line above allows https only
        content: bytes = response.read()
    return content


def fetch(source: SourceFile, folder: Path, *, get: Download = download) -> Path:
    """Return the path of the file in this folder, after downloading it if it isn't there."""
    path = folder / f"{source.sha256[:12]}-{source.address.rpartition('/')[2].partition('?')[0]}"
    content = path.read_bytes() if path.exists() else get(source.address)
    found = hashlib.sha256(content).hexdigest()
    if found != source.sha256:
        msg = f"{path if path.exists() else source.address} has checksum {found}, and not {source.sha256}"
        raise ValueError(msg)
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path
