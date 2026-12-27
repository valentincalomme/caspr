"""Says what the fields of HelpSteer2 and HelpSteer3 mean: people who judged the answers of language models.

Spec: specs/data/helpsteer.md
"""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from caspr.core.requests import Rank
from caspr.data.adapters import Adapter, Constant, Corpus, Derive, Take, TakeSegment, UnusableError
from caspr.data.records import LANGUAGES, At, Choice, Language
from caspr.data.sources import ListSource, Raw, lines_source

type Paths = Callable[[], Sequence[Path]]

CRITERIA = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")
SCORES = range(5)
COMPARED: tuple[Language, ...] = ("en", "nl", "fr", "de", "es", "zh", "ja")  # in HelpSteer3
NEXT_TURN = "<extra_id_1>"  # stands between the turns of a conversation in HelpSteer2
SEGMENTS = (
    TakeSegment(key="prompt", into="prompt"),
    TakeSegment(key="first", into="answer"),
    TakeSegment(key="second", into="answer"),
)
FIRST, SECOND = At(1), At(2)


def helpsteer2(paths: Paths, *, language: Language) -> Corpus:
    """Two answers to one prompt, with scores from 0 to 4 on five criteria. All in English.

    `paths` is only called when the answers are read, because it can download the files.
    """
    if language != "en":
        msg = f"HelpSteer2 is only in en, not in {language}"
        raise ValueError(msg)
    return Corpus(
        name="helpsteer2",
        open=lambda: ListSource(_scored(paths())),
        adapter=Adapter(
            segments=SEGMENTS,
            labels=(
                *(Derive(into=criterion, function=_scores(criterion)) for criterion in CRITERIA),
                Constant(into="language", answer=Choice(LANGUAGES[language])),
            ),
        ),
    )


def helpsteer3(paths: Paths, *, language: Language) -> Corpus:
    """Two answers to one prompt, and which one people prefer. Questions about code are left out.

    `paths` is only called when the answers are read, because it can download the files.
    """
    if language not in COMPARED:
        msg = f"HelpSteer3 is read in {', '.join(COMPARED)}, not in {language}"
        raise ValueError(msg)
    return Corpus(
        name="helpsteer3",
        open=lambda: ListSource(_compared(paths(), LANGUAGES[language])),
        adapter=Adapter(
            segments=SEGMENTS,
            labels=(
                Derive(into="preference", function=_preference),
                Take(key="domain", into="domain"),
                Constant(into="language", answer=Choice(LANGUAGES[language])),
            ),
        ),
    )


def _lines(paths: Sequence[Path]) -> Iterator[Raw]:
    for path in paths:
        source = lines_source(path)
        yield from (source[position] for position in range(len(source)))


def _scored(paths: Sequence[Path]) -> list[Raw]:
    """Put the two answers to a prompt together. They are on lines that follow each other."""
    lines = list(_lines(paths))
    pairs = list(zip(lines[::2], lines[1::2], strict=False))
    if len(lines) % 2 or any(first["prompt"] != second["prompt"] for first, second in pairs):
        msg = "every prompt of HelpSteer2 should be on two lines that follow each other"
        raise ValueError(msg)
    return [
        {
            "prompt": first["prompt"],
            "turns": str(first["prompt"]).count(NEXT_TURN) + 1,
            "first": first["response"],
            "second": second["response"],
            **{criterion: (first[criterion], second[criterion]) for criterion in CRITERIA},
        }
        for first, second in pairs
    ]


def _compared(paths: Sequence[Path], language: str) -> list[Raw]:
    """Take the comparisons in one language. For code, the language is that of the code, so those are never taken."""
    found: list[Raw] = []
    for line in _lines(paths):
        turns = line["context"]
        if line["language"] == language and isinstance(turns, list):
            found.append(
                {
                    "prompt": turns[0]["content"],
                    "turns": len(turns),
                    "first": line["response1"],
                    "second": line["response2"],
                    "preferred": line["overall_preference"],
                    "domain": line["domain"],
                }
            )
    return found


def _scores(criterion: str) -> Callable[[Raw], Iterator[tuple[Choice | Rank, At]]]:
    """Give both answers their score, as a choice and as a rank."""

    def scores(raw: Raw) -> Iterator[tuple[Choice | Rank, At]]:
        _refuse_conversations(raw)
        found = raw[criterion]
        if not isinstance(found, tuple) or not set(found) <= set(SCORES):
            reason = f"unknown {criterion}"
            raise UnusableError(reason)
        for score, at in zip(found, (FIRST, SECOND), strict=True):
            yield _nearest_first(score), at
            yield Rank(score), at

    return scores


def _nearest_first(score: int) -> Choice:
    """Say that a score that is one off is less wrong than one that is two off."""
    others = ([str(one) for one in SCORES if abs(one - score) == distance] for distance in SCORES[1:])
    return Choice(str(score), then=tuple(tuple(group) for group in others if group))


def _preference(raw: Raw) -> Iterator[tuple[Rank, At]]:
    """Give the preferred answer a higher rank. How strongly it is preferred is not used."""
    _refuse_conversations(raw)
    preferred = int(str(raw["preferred"]))  # from -3, the first is much better, to 3, the second is
    yield Rank(int(preferred < 0)), FIRST
    yield Rank(int(preferred > 0)), SECOND


def _refuse_conversations(raw: Raw) -> None:
    if raw["turns"] != 1:
        reason = "several turns"
        raise UnusableError(reason)
