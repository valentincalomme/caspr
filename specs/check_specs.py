"""Checks the specs: are they complete, does every promise of a built part have a test, and do the links to code and
thesis still hold? Prints an overview. The rules are in specs/README.md.

  python specs/check_specs.py
"""
import ast
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

FIELDS = ("id", "status", "built", "code", "thesis", "needed for")
SECTIONS = ("Purpose", "Promises", "Not included", "Open questions")
NOT_SPECS = ("README.md", "template.md")
PROMISE = re.compile(r"^- \*\*([A-Z][A-Z0-9_]*-\d+)\*\* (.+)$", re.MULTILINE)


@dataclass(frozen=True, kw_only=True)
class Spec:
    path: str
    fields: dict[str, str]
    sections: tuple[str, ...]
    promises: tuple[tuple[str, str], ...]

    @property
    def active(self) -> tuple[str, ...]:
        """The promises that still hold."""
        return tuple(name for name, text in self.promises if not text.startswith("Dropped"))


def read_spec(path: Path, root: Path) -> Spec:
    text = path.read_text(encoding="utf-8")
    header = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    lines = header[1].splitlines() if header else []
    fields = {key.strip(): value.strip() for key, _, value in (line.partition(":") for line in lines)}
    sections = tuple(re.findall(r"^## (.+)$", text, re.MULTILINE))
    return Spec(path=path.relative_to(root).as_posix(), fields=fields, sections=sections, promises=tuple(PROMISE.findall(text)))


def tested_promises(root: Path) -> Iterator[tuple[str, str]]:
    """Every (test file, promise) named in a pytest.mark.spec(...)."""
    for folder in ("tests", "design_checks"):
        for path in sorted((root / folder).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.mark.spec":
                    for argument in node.args:
                        yield path.relative_to(root).as_posix(), str(ast.literal_eval(argument))


def thesis_headings(root: Path) -> set[str]:
    pages = sorted((root / "paper").glob("[0-9]-*.md"))
    return {title for page in pages for title in re.findall(r"^#+ (\d.*)$", page.read_text(encoding="utf-8"), re.MULTILINE)}


def problems_in(spec: Spec, *, root: Path, tested: set[str], headings: set[str]) -> Iterator[str]:
    missing = [field for field in FIELDS if not spec.fields.get(field)]
    if missing:
        yield f"missing fields: {', '.join(missing)}"
        return
    fields = spec.fields
    if fields["status"] not in ("proposed", "settled"):
        yield f"status is '{fields['status']}', not proposed or settled"
    if fields["built"] not in ("yes", "no"):
        yield f"built is '{fields['built']}', not yes or no"
    if not re.fullmatch(r"all|none|(?:[A-E]|S\d)(?:, (?:[A-E]|S\d))*", fields["needed for"]):
        yield f"needed for is '{fields['needed for']}', not all, none, or experiments such as A, B"
    if fields["thesis"] != "none" and fields["thesis"] not in headings:
        yield f"no section '{fields['thesis']}' in paper/"
    if spec.sections != SECTIONS:
        yield f"the sections are not: {', '.join(SECTIONS)}"
    if not spec.promises:
        yield "no promises"
    for name, _ in spec.promises:
        if name.rpartition("-")[0] != fields["id"]:
            yield f"{name} does not start with {fields['id']}"
    if fields["built"] == "yes":
        yield from problems_when_built(spec, root=root, tested=tested)


def problems_when_built(spec: Spec, *, root: Path, tested: set[str]) -> Iterator[str]:
    for name in spec.active:
        if name not in tested:
            yield f"{name} has no test"
    code = root / spec.fields["code"]
    if not code.exists():
        yield f"{spec.fields['code']} does not exist"
        return
    modules = sorted(code.rglob("*.py")) if code.is_dir() else [code]
    if not any(f"Spec: {spec.path}" in module.read_text(encoding="utf-8") for module in modules):
        yield f"{spec.fields['code']} has no line 'Spec: {spec.path}'"


def check(root: Path) -> tuple[list[Spec], list[str]]:
    """All specs, and everything that is wrong with them."""
    paths = [path for path in sorted((root / "specs").rglob("*.md")) if path.name not in NOT_SPECS]
    specs = [read_spec(path, root) for path in paths]
    tests, headings = list(tested_promises(root)), thesis_headings(root)
    tested = {name for _, name in tests}
    active = {name for spec in specs for name in spec.active}
    problems = [f"{spec.path}: {p}" for spec in specs for p in problems_in(spec, root=root, tested=tested, headings=headings)]
    names = [name for spec in specs for name, _ in spec.promises]
    problems += [f"{name} is used twice" for name in sorted({name for name in names if names.count(name) > 1})]
    problems += [f"{path}: tests {name}, which is not a promise in any spec" for path, name in tests if name not in active]
    return specs, problems


def main(root: Path) -> int:
    specs, problems = check(root)
    tested = {name for _, name in tested_promises(root)}
    for spec in specs:
        state = f"{spec.fields.get('status', '?')}, {'built' if spec.fields.get('built') == 'yes' else 'not built'}"
        print(f"{spec.path}: {state}, {len(tested & set(spec.active))} of {len(spec.active)} promises tested")
    print("\n".join(problems) or "no problems")
    return int(bool(problems))


if __name__ == "__main__":  # pragma: no cover, only passes the folder on
    sys.exit(main(Path(__file__).resolve().parent.parent))
