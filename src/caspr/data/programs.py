"""Reads programs from Rosetta Code: the same problems, solved in many programming languages.

Spec: specs/data/programs.md
"""

import ast
import io
import random
import tokenize
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import accumulate

from caspr.data.adapters import Adapter, Corpus, Derive, Take, TakeSegment, UnusableError
from caspr.data.manifest import Files
from caspr.data.records import At, Choice, Language
from caspr.data.sources import ListSource, Raw, parquet_source

ENOUGH = 500  # programs. A programming language with fewer is not used
PARTS: tuple[tuple[type[ast.stmt], str], ...] = (
    (ast.For, "loop"),
    (ast.While, "loop"),
    (ast.If, "condition"),
    (ast.FunctionDef, "function"),
    (ast.ClassDef, "class"),
    (ast.Import, "import"),
    (ast.ImportFrom, "import"),
    (ast.Return, "return"),
    (ast.Assign, "assignment"),
)


def programs(file: Files, *, language: Language) -> Corpus:  # noqa: ARG001, programs are in no natural language
    """Programs in the languages that have enough of them."""
    return Corpus(
        name="rosetta_code",
        open=lambda: ListSource(_common(file)),
        adapter=Adapter(
            segments=(TakeSegment(key="code", into="program"),),
            labels=(Take(key="language_name", into="programming_language"),),
            belongs_with=("task_url",),
            clean=_clean,
        ),
    )


def program_pairs(file: Files, *, language: Language) -> Corpus:  # noqa: ARG001
    """Two programs in different languages, and whether they solve the same problem."""
    return Corpus(
        name="program_pairs",
        open=lambda: ListSource(_pairs(_common(file))),
        adapter=Adapter(
            segments=(TakeSegment(key="first", into="program"), TakeSegment(key="second", into="program")),
            labels=(Take(key="same", into="same_problem"),),
            belongs_with=("first problem", "second problem"),
            clean=_clean,
        ),
    )


def program_parts(file: Files, *, language: Language) -> Corpus:  # noqa: ARG001
    """Programs in Python, with what the parser of Python 3 says about every stretch."""
    return Corpus(
        name="program_parts",
        open=lambda: ListSource([line for line in _common(file) if line["language_name"] == "Python"]),
        adapter=Adapter(
            segments=(TakeSegment(key="code", into="program"),),
            labels=(Derive(into="program_part", function=_parts),),
            belongs_with=("task_url",),
            clean=_clean,
        ),
    )


def _clean(text: str) -> str:
    """Write spaces as spaces. On the website, empty lines hold one that can't be broken, which no parser accepts."""
    return text.replace("\xa0", " ").rstrip()


def _common(file: Files) -> list[Raw]:
    source = parquet_source(file("rosetta_code"))
    lines = [source[position] for position in range(len(source))]
    count = Counter(line["language_name"] for line in lines)
    return [line for line in lines if count[line["language_name"]] >= ENOUGH]


def _pairs(lines: list[Raw]) -> list[Raw]:
    """Take the problems two by two, and pair every program once: with one of its own problem, or of the other.

    So a pair never connects more than two problems, and those can stay in the same split.
    """
    problems: defaultdict[str, list[Raw]] = defaultdict(list)
    for line in lines:
        problems[str(line["task_url"])].append(line)
    rng = random.Random("pairs of programs")  # noqa: S311, this is not about secrets
    names = rng.sample(sorted(problems), k=len(problems))
    found: list[Raw] = []
    for one, other in zip(names[::2], names[1::2], strict=False):
        first, second = (rng.sample(problems[name], k=len(problems[name])) for name in (one, other))
        # Of every four programs per problem, two are a pair of their own and two are paired with the other problem
        for start in range(0, min(len(first), len(second)) - 3, 4):
            a, b = first[start : start + 4], second[start : start + 4]
            found += [_pair(a[0], a[1]), _pair(b[0], b[1]), _pair(a[2], b[2]), _pair(a[3], b[3])]
    return [pair for pair in found if pair["languages"] == 2]  # noqa: PLR2004, different ones


def _pair(first: Raw, second: Raw) -> Raw:
    return {
        "first": first["code"],
        "second": second["code"],
        "first problem": first["task_url"],
        "second problem": second["task_url"],
        "languages": len({first["language_name"], second["language_name"]}),
        "same": "yes" if first["task_url"] == second["task_url"] else "no",
    }


def _parts(raw: Raw) -> Iterator[tuple[Choice, At]]:
    """Ask the parser for statements, and the tokenizer for comments. The program is never run."""
    code = _clean(str(raw["code"]))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            statements = [one for one in ast.walk(ast.parse(code)) if isinstance(one, ast.stmt)]
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (SyntaxError, ValueError, RecursionError) as error:  # such as a program in Python 2
        reason = "not valid in Python 3"
        raise UnusableError(reason) from error
    lines = code.splitlines(keepends=True)
    starts = list(accumulate(map(len, lines), initial=0))
    for statement in statements:
        kind = next((name for shape, name in PARTS if isinstance(statement, shape)), None)
        if kind is not None:
            # The parser counts bytes
            start, end = (
                starts[line - 1] + len(lines[line - 1].encode()[:column].decode())
                for line, column in (
                    (statement.lineno, statement.col_offset),
                    (statement.end_lineno or 0, statement.end_col_offset or 0),
                )
            )
            yield Choice(kind), At(0, start, end)
    for token in tokens:
        if token.type == tokenize.COMMENT:
            start = starts[token.start[0] - 1] + token.start[1]
            yield Choice("comment"), At(0, start, start + len(token.string))
