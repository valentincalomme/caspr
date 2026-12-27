"""Tests of downloading and checking files. Nothing is really downloaded."""

import hashlib
import io
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from caspr.data.manifest import SourceFile, download, fetch, read_manifest

ROOT = Path(__file__).resolve().parents[2]
CONTENT = b"two\tcolumns\n"


def source(content: bytes = CONTENT) -> SourceFile:
    """A source that expects this content."""
    digest = hashlib.sha256(content).hexdigest()
    return SourceFile(
        address="https://example.org/a/file.txt", version="1", sha256=digest, licence="MIT", cite="Nobody"
    )


def test_the_real_manifest_can_be_read() -> None:
    """Every source we use is complete."""
    assert "sick" in read_manifest(ROOT / "data" / "manifest.toml")


@pytest.mark.parametrize("change", ['cite = ""', 'cite = "x"\nextra = "y"', ""])
def test_an_incomplete_source_is_an_error(tmp_path: Path, change: str) -> None:
    """An empty, an unknown and a missing field are all refused."""
    text = f'[a]\naddress = "x"\nversion = "x"\nsha256 = "x"\nlicence = "x"\n{change}\n'
    (tmp_path / "manifest.toml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"'a' in .* needs exactly these fields"):
        read_manifest(tmp_path / "manifest.toml")


def test_a_dataset_can_have_several_files(tmp_path: Path) -> None:
    """Each has a checksum of its own, and the rest is the same for all."""
    text = """[a]
address = "https://example.org/v1/"
version = "1"
licence = "MIT"
cite = "Nobody"

[a.files]
"en/test.txt" = "12"
"nl/test.txt" = "34"
"""
    (tmp_path / "manifest.toml").write_text(text, encoding="utf-8")
    found = read_manifest(tmp_path / "manifest.toml")
    assert set(found) == {"a/en/test.txt", "a/nl/test.txt"}
    assert found["a/nl/test.txt"] == SourceFile(
        address="https://example.org/v1/nl/test.txt", version="1", sha256="34", licence="MIT", cite="Nobody"
    )


def test_a_file_is_downloaded_once(tmp_path: Path) -> None:
    """The second time, the file that is there is used, and it is what was downloaded."""
    asked: list[str] = []

    def get(address: str) -> bytes:
        asked.append(address)
        return CONTENT

    first, second = (fetch(source(), tmp_path / "raw", get=get) for _ in range(2))
    assert first == second
    assert first.read_bytes() == CONTENT
    assert asked == ["https://example.org/a/file.txt"]


def test_questions_in_an_address_are_not_in_the_name_of_the_file(tmp_path: Path) -> None:
    """Windows can't save a file with a question mark in its name."""
    asked = replace(source(), address="https://example.org/a/download?id=1&confirm=t")
    assert fetch(asked, tmp_path, get=lambda _: CONTENT).name.endswith("-download")


def test_a_wrong_download_is_refused_and_not_kept(tmp_path: Path) -> None:
    """A source that changed since we wrote down its checksum stops everything."""
    with pytest.raises(ValueError, match=r"example\.org/a/file\.txt has checksum"):
        fetch(source(), tmp_path, get=lambda _: b"changed")
    assert not list(tmp_path.iterdir())


def test_a_file_that_was_changed_later_is_refused(tmp_path: Path) -> None:
    """It is not repaired silently either."""
    path = fetch(source(), tmp_path, get=lambda _: CONTENT)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="has checksum"):
        fetch(source(), tmp_path, get=lambda _: CONTENT)
    assert path.read_bytes() == b"changed"


def test_a_download_reads_the_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bytes come back as they are."""
    monkeypatch.setattr(urllib.request, "urlopen", lambda address: io.BytesIO(address.encode()))
    assert download("https://example.org") == b"https://example.org"


def test_only_https_is_allowed() -> None:
    """A manifest can't point to a local file or to an address without protection."""
    with pytest.raises(ValueError, match="only https"):
        download("file:///etc/passwd")
