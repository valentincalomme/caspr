"""The packages stay independent: imports point one way. See docs/implementation.md, 8.1."""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "caspr"
# What each package may import, next to itself and the standard library
ALLOWED = {
    "core": set[str](),
    "data": {"caspr.core", "pyarrow"},
    "model": {"caspr.core", "torch"},
    "objective": {"torch"},
    "evaluation": {"caspr.core", "torch"},
    "training": {"caspr.core", "caspr.model", "caspr.objective", "torch"},
    "tracking": {"mlflow"},
    "experiments": {
        "caspr.core",
        "caspr.data",
        "caspr.model",
        "caspr.objective",
        "caspr.evaluation",
        "caspr.training",
        "caspr.tracking",
        "pydantic",
        "pydantic_core",
        "torch",
    },
}


def imports(source: str) -> Iterator[str]:
    """Every imported module, as `caspr.<package>` or as the name of the library."""
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{'.' * node.level}{node.module or ''}"]
        for name in names:
            yield ".".join(name.split(".")[:2]) if name.startswith("caspr") else name.partition(".")[0] or name


def test_every_package_has_a_rule() -> None:
    """A new package can't slip past the rules."""
    assert {path.parent.name for path in PACKAGE.glob("*/__init__.py")} == set(ALLOWED)


@pytest.mark.parametrize("package", ALLOWED)
def test_packages_only_import_what_they_may(package: str) -> None:
    """Data and model don't know each other, and only the experiments know both."""
    allowed = ALLOWED[package] | {f"caspr.{package}"} | sys.stdlib_module_names
    for path in (PACKAGE / package).rglob("*.py"):
        assert set(imports(path.read_text(encoding="utf-8"))) <= allowed, path.name


def test_the_rules_see_every_way_to_import() -> None:
    """Plain, nested and relative imports are all found, so none can hide."""
    source = "import torch.nn\nfrom caspr.data.segments import Segment\ndef f():\n    from ..data import x\n"
    assert set(imports(source)) == {"torch", "caspr.data", "..data"}
