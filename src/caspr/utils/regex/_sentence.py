import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

SENTENCE_SPLIT_RE = re.compile(
    r"""
    # 1. End punctuation
    (?P<end>[.!?]+)
    # 2. Optional quotes/brackets after it
    (?P<close>["')\]]*)
    # 3. Whitespace before next sentence
    \s+
    # 4. Next sentence starts with a capital/digit
    (?=[A-Z0-9])
    """,
    re.VERBOSE,
)

ABBREVIATIONS = {"Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "vs."}


def get_sentences(text: str) -> Iterable[str]:
    sentences = []
    start = 0
    for m in SENTENCE_SPLIT_RE.finditer(text):
        end = m.end()
        candidate = text[start:end].strip()
        if candidate and candidate.split()[-1] not in ABBREVIATIONS:
            sentences.append(candidate)
            start = end
    # last chunk
    last = text[start:].strip()
    if last:
        sentences.append(last)
    return sentences
