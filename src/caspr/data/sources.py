"""Downloads the files in the manifest, and checks that they are the right ones.

Spec: specs/data/sources.md
"""

import hashlib
import tomllib
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path

type Download = Callable[[str], bytes]


@dataclass(frozen=True, kw_only=True)
class Source:
    """One file, and where it comes from."""

    address: str
    version: str
    sha256: str
    licence: str
    cite: str


def read_manifest(path: Path) -> Mapping[str, Source]:
    """Read all sources, by name."""
    sources = {}
    for name, entry in tomllib.loads(path.read_text(encoding="utf-8")).items():
        expected = {field.name for field in fields(Source)}
        if set(entry) != expected or not all(entry.values()):
            msg = f"'{name}' in {path} needs exactly these fields, all filled in: {', '.join(sorted(expected))}"
            raise ValueError(msg)
        sources[name] = Source(**entry)
    return sources


def download(address: str) -> bytes:
    """Get a file over https."""
    if not address.startswith("https://"):
        msg = f"only https is allowed, got '{address}'"
        raise ValueError(msg)
    with urllib.request.urlopen(address) as response:  # noqa: S310, the line above allows https only
        content: bytes = response.read()
    return content


def fetch(source: Source, folder: Path, *, get: Download = download) -> Path:
    """Return the path of the file in this folder, after downloading it if it isn't there."""
    path = folder / f"{source.sha256[:12]}-{source.address.rpartition('/')[2]}"
    content = path.read_bytes() if path.exists() else get(source.address)
    found = hashlib.sha256(content).hexdigest()
    if found != source.sha256:
        msg = f"{path if path.exists() else source.address} has checksum {found}, and not {source.sha256}"
        raise ValueError(msg)
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path
