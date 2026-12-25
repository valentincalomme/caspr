"""Tests of specs/check_specs.py: every way in which specs, tests, code and thesis can drift apart is reported."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_specs", ROOT / "specs" / "check_specs.py")
assert _spec and _spec.loader
check_specs = importlib.util.module_from_spec(_spec)
sys.modules["check_specs"] = check_specs
_spec.loader.exec_module(check_specs)

GOOD = """---
id: MERGE
status: settled
built: yes
code: src/merge.py
thesis: 3.2.3 Gates
needed for: A, S1
---
# Merge

## Purpose
Merges.

## Promises
- **MERGE-1** Every vector has length 1.
- **MERGE-2** Dropped, replaced by MERGE-1.

## Not included
- Nothing.

## Open questions
- None.
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A small project in which everything is in order."""
    files = {
        "specs/README.md": "No spec.",
        "specs/model/merge.md": GOOD,
        "src/merge.py": '"""Merges.\n\nSpec: specs/model/merge.md\n"""\n',
        "paper/3-caspr.md": "### 3.2.3 Gates\n",
        "tests/test_merge.py": 'import pytest\n\n@pytest.mark.spec("MERGE-1")\ndef test_length(): ...\n',
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_a_project_in_order_has_no_problems(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The overview counts promises that still hold, and leaves out dropped ones."""
    assert check_specs.main(project) == 0
    assert capsys.readouterr().out == "specs/model/merge.md: settled, built, 1 of 1 promises tested\nno problems\n"


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("status: settled\n", "", "missing fields: status"),
        ("---\nid", "id", "missing fields: id, status, built, code, thesis, needed for"),
        ("status: settled", "status: done", "status is 'done'"),
        ("built: yes", "built: maybe", "built is 'maybe'"),
        ("needed for: A, S1", "needed for: Z", "needed for is 'Z'"),
        ("3.2.3 Gates", "3.2.4 Gates", "no section '3.2.4 Gates'"),
        ("## Purpose", "## Goal", "the sections are not"),
        ("- **MERGE-", "- MERGE-", "no promises"),
        ("**MERGE-2** Dropped", "**READER-2** Dropped", "READER-2 does not start with MERGE"),
        ("**MERGE-2** Dropped", "**MERGE-1** Dropped", "MERGE-1 is used twice"),
        ("**MERGE-2** Dropped, replaced", "**MERGE-2** Not", "MERGE-2 has no test"),
        ("src/merge.py", "src/gone.py", "src/gone.py does not exist"),
        ("src/merge.py", "tests", "tests has no line 'Spec: specs/model/merge.md'"),
        ("MERGE-1** Every", "MERGE-3** Every", "tests MERGE-1, which is not a promise"),
    ],
)
def test_every_kind_of_drift_is_reported(project: Path, old: str, new: str, problem: str) -> None:
    """One change to a spec in order gives the matching problem, and a failing check."""
    path = project / "specs/model/merge.md"
    path.write_text(GOOD.replace(old, new), encoding="utf-8")
    assert any(problem in line for line in check_specs.check(project)[1])
    assert check_specs.main(project) == 1


def test_a_part_that_is_not_built_needs_no_code_or_tests(project: Path) -> None:
    """A spec can be written long before its code."""
    path = project / "specs/model/merge.md"
    path.write_text(GOOD.replace("built: yes", "built: no"), encoding="utf-8")
    (project / "src/merge.py").unlink()
    (project / "tests/test_merge.py").unlink()
    assert check_specs.check(project)[1] == []


def test_the_specs_of_this_repository_are_in_order() -> None:
    """The check runs on the real specs with every test run."""
    assert check_specs.check(ROOT)[1] == []
