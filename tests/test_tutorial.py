"""The tutorial only shows code that is tested, and leaves out nothing that a user can run."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = {path.name: path.read_text(encoding="utf-8") for path in sorted((ROOT / "tutorial").glob("*.md"))}
USAGE = sorted((ROOT / "tests" / "usage").glob("*.*"))
SHOWN = re.compile(r'^--8<-- "([^":]+)(?::([^"]+))?"$', re.MULTILINE)


def sections(path: Path) -> set[str]:
    """Return the names of the marked parts of a file, and refuse one that isn't closed."""
    text = path.read_text(encoding="utf-8")
    started, ended = (re.findall(rf"# --8<-- \[{edge}:([\w-]+)\]", text) for edge in ("start", "end"))
    assert started == ended, path.name
    return set(started)


@pytest.mark.parametrize("page", PAGES)
def test_pages_hold_no_code_of_their_own(page: str) -> None:
    """A copy of code would not be tested, and would go out of date."""
    for language, block in re.findall(r"^```(python|toml)\n(.*?)^```$", PAGES[page], re.MULTILINE | re.DOTALL):
        assert not SHOWN.sub("", block).strip(), language


def test_every_marked_part_is_shown() -> None:
    """What a page shows exists, and what is marked to be shown is on a page."""
    shown = {match for text in PAGES.values() for match in SHOWN.findall(text)}
    python = {(f"tests/usage/{path.name}", name) for path in USAGE if path.suffix == ".py" for name in sections(path)}
    files = {(f"tests/usage/{path.name}", "") for path in USAGE if path.suffix == ".toml"}
    assert shown == python | files


def test_every_page_is_in_the_menu() -> None:
    """The menu is written by hand, so a new page could be forgotten."""
    menu = re.findall(r'"([\w-]+\.md)"', (ROOT / "zensical.toml").read_text(encoding="utf-8"))
    assert sorted(menu) == sorted(PAGES)


def test_every_command_is_explained() -> None:
    """The commands in the pages exist, and no command is left out."""
    commands = {
        f"caspr.{path.parent.name}.{path.stem}"
        for path in (ROOT / "src" / "caspr").rglob("*.py")
        if 'if __name__ == "__main__"' in path.read_text(encoding="utf-8")
    }
    assert set(re.findall(r"python -m (caspr[\w.]+)", "\n".join(PAGES.values()))) == commands
