"""The tutorial only shows code that is tested, and leaves out nothing that a user can run.

The code stands in the pages themselves, so that they can be read anywhere. After changing an example, write it into
the pages again with:

  uv run python tests/test_tutorial.py
"""

import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = {path.name: path.read_text(encoding="utf-8") for path in sorted((ROOT / "tutorial").glob("*.md"))}
USAGE = sorted((ROOT / "tests" / "usage").glob("*.*"))
SHOWN = re.compile(r"^<!-- code: ([^: ]+)(?::([\w-]+))? -->$", re.MULTILINE)
BLOCK = re.compile(r"^<!-- code: ([^: ]+)(?::([\w-]+))? -->\n```(\w+)\n.*?^```$", re.MULTILINE | re.DOTALL)
MARK = "# --8<--"


def sections(path: Path) -> set[str]:
    """Return the names of the marked parts of a file, and refuse one that isn't closed."""
    text = path.read_text(encoding="utf-8")
    started, ended = (re.findall(rf"# --8<-- \[{edge}:([\w-]+)\]", text) for edge in ("start", "end"))
    assert started == ended, path.name
    return set(started)


def example(file: str, name: str | None) -> str:
    """Return one marked part of a file, or all of it, without the marks."""
    text = (ROOT / file).read_text(encoding="utf-8")
    if name:
        text = text.split(f"{MARK} [start:{name}]\n")[1].split(f"{MARK} [end:{name}]")[0]
    lines = [line for line in text.splitlines() if MARK not in line]
    return textwrap.dedent("\n".join(lines)).strip("\n")


def written(page: str) -> str:
    """Return a page with its code as it is in the examples now."""
    return BLOCK.sub(
        lambda found: f"{found[0].splitlines()[0]}\n```{found[3]}\n{example(found[1], found[2])}\n```", page
    )


@pytest.mark.parametrize("page", PAGES)
def test_pages_show_the_examples_as_they_are(page: str) -> None:
    """If this fails, run this file as a script. The code in a page is a copy, and would go out of date."""
    assert PAGES[page] == written(PAGES[page])


@pytest.mark.parametrize("page", PAGES)
def test_pages_hold_no_code_of_their_own(page: str) -> None:
    """Such code would not be tested."""
    assert not re.findall(r"^```(?:python|toml)$", BLOCK.sub("", PAGES[page]), re.MULTILINE)


def test_every_marked_part_is_shown() -> None:
    """What a page shows exists, and what is marked to be shown is on a page."""
    shown = {match for text in PAGES.values() for match in SHOWN.findall(text)}
    python = {(f"tests/usage/{path.name}", name) for path in USAGE if path.suffix == ".py" for name in sections(path)}
    files = {(f"tests/usage/{path.name}", "") for path in USAGE if path.suffix == ".toml"}
    assert python | files <= shown
    assert all((ROOT / file).is_file() for file, _ in shown)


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


if __name__ == "__main__":
    for name, page in PAGES.items():
        (ROOT / "tutorial" / name).write_text(written(page), encoding="utf-8")
