"""Hypothesis strategies for tokenizers."""

from hypothesis import strategies as st

from caspr.tokenizer import (
    PreTrainedTokenizer,
    RandomTokenizer,
    Tokenizer,
    WindowTokenizer,
    WordTokenizer,
)


def tokenizers(*, include_pre_trained: bool = False) -> st.SearchStrategy[Tokenizer]:
    """Sample tokenizers."""
    strats = [
        st.just(Tokenizer()),
        st.just(WordTokenizer()),
        random_tokenizers(),
        window_tokenizers(),
    ] + [pre_trained_tokenizers()] * include_pre_trained

    return st.one_of(strats)


def window_tokenizers() -> st.SearchStrategy[WindowTokenizer]:
    """Sample window tokenizers."""

    @st.composite
    def _window_tokenizer(draw: st.DrawFn) -> WindowTokenizer:
        window_size = draw(st.integers(min_value=1))
        return WindowTokenizer(
            window_size=window_size,
            offset=draw(st.integers(min_value=0, max_value=window_size)),
        )

    return _window_tokenizer()


def random_tokenizers() -> st.SearchStrategy[RandomTokenizer]:
    """Sample window tokenizers."""

    @st.composite
    def _random_tokenizer(draw: st.DrawFn) -> RandomTokenizer:
        min_length = draw(st.integers(min_value=1))
        max_length = draw(st.integers(min_value=min_length))
        seed = draw(st.floats() | st.text() | st.none())

        return RandomTokenizer(min_length=min_length, max_length=max_length, seed=seed)

    return _random_tokenizer()


def pre_trained_tokenizers(top_n: int = -1) -> st.SearchStrategy[PreTrainedTokenizer]:
    """Sample pre-trained tokenizers."""

    def _cache_size(path: str) -> float:
        # Prefer models already present in cache; missing files go last.
        try:
            return (
                (PreTrainedTokenizer.cache_folder / path)
                .with_suffix(".json")
                .stat()
                .st_size
            )
        except FileNotFoundError:
            return float("inf")

    supported_models = st.sampled_from(
        sorted(PreTrainedTokenizer.supported_models(), key=_cache_size)[: max(0, top_n)]
    )

    cache: dict[str, PreTrainedTokenizer] = {}

    @st.composite
    def _pre_trained_tokenizer(draw: st.DrawFn) -> PreTrainedTokenizer:
        path = draw(supported_models)
        return cache.setdefault(path, PreTrainedTokenizer(path=path, cached=True))

    return _pre_trained_tokenizer()
