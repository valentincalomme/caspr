from hypothesis import strategies as st

from caspr.tokenizer import (
    PreTrainedTokenizer,
    RandomTokenizer,
    Tokenizer,
    WindowTokenizer,
    WordTokenizer,
)


def tokenizers() -> st.SearchStrategy[Tokenizer]:
    """Sample tokenizers."""
    return st.one_of(
        st.just(Tokenizer()),
        word_tokenizers(),
        random_tokenizers(),
        window_tokenizers(),
        pre_trained_tokenizers(),
    )


def word_tokenizers() -> st.SearchStrategy[WordTokenizer]:
    """Sample word tokenizers."""
    return st.just(WordTokenizer())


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


def pre_trained_tokenizers() -> st.SearchStrategy[PreTrainedTokenizer]:
    """Sample pre-trained tokenizers."""

    @st.composite
    def _pre_trained_tokenizer(draw: st.DrawFn) -> PreTrainedTokenizer:
        path = draw(st.sampled_from(list(PreTrainedTokenizer.supported_models())))
        return PreTrainedTokenizer(path=path, cached=True)

    return _pre_trained_tokenizer()
