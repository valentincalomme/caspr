import operator
from collections.abc import Iterable
from pathlib import Path
from typing import override

from tokenizers import Tokenizer as HFTokenizer

from caspr.tokenizer import Tokenizer


class PreTrainedTokenizer(Tokenizer):
    """Split text with a pre-trained Hugging Face tokenizer."""

    __slots__ = ("__path", "__tokenizer")

    __tokenizer: HFTokenizer

    __cache_folder = Path(".cache/tokenizers")

    def __init__(self, /, path: Path | str, *, cached: bool = True) -> None:
        """If `cached`, the tokenizer will be fetched from the cache, if available."""
        self.__path = Path(path)
        cached_path = self.__cache_folder / self.__path.with_suffix(".json")

        loaded: bool = False

        if cached and cached_path.exists():
            self.__tokenizer = HFTokenizer.from_file(cached_path.as_posix())
            loaded = True

        if not loaded:
            self.__tokenizer = HFTokenizer.from_pretrained(self.__path.as_posix())

        if cached and not cached_path.exists():
            cached_path.parent.mkdir(parents=True, exist_ok=True)
            self.__tokenizer.save(cached_path.as_posix())

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Split text into contiguous spans from the tokenizer offsets.

        Overlapping offsets are merged. Characters not covered by the tokenizer
        yield single-character spans. The order of spans follows the input.
        """
        encoding = self.__tokenizer.encode(text)

        coverage: dict[int, tuple[int, int]] = {}
        """Mapping between each input character and a span"""

        mapping: dict[tuple[int, int], tuple[int, int]] = {}
        """Mapping between the original spans and the final ones."""

        for start, end in encoding.offsets:
            for idx in range(start, end):
                span = coverage.setdefault(idx, (start, end))
                if span != (start, end):
                    # If the character is covered by two spans, we merge them
                    coverage[idx] = (min(span[0], start), max(span[1], end))
                    # And we ensure that both spans now map to that merged span
                    mapping[start, end] = mapping[span] = coverage[idx]

        yield from (
            len(text[start:end])
            for start, end in sorted(
                {
                    mapping.get(
                        coverage.get(idx, (idx, idx + 1)),
                        coverage.get(idx, (idx, idx + 1)),
                    )
                    for idx in range(len(text))
                },
                key=operator.itemgetter(0),
            )
        )

    @override
    def __repr__(self) -> str:
        return super().__repr__() + f"[{self.__path}]"
