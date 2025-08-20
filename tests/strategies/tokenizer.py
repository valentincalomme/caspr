from hypothesis.strategies import (
    DrawFn,
    SearchStrategy,
    composite,
    floats,
    integers,
    none,
    text,
)

from caspr.tokenizer import RandomTokenizer, WindowTokenizer


def window_tokenizers() -> SearchStrategy[WindowTokenizer]:
    """Sample window tokenizers."""

    @composite
    def _window_tokenizer(draw: DrawFn) -> WindowTokenizer:
        window_size = draw(integers(min_value=1))
        return WindowTokenizer(
            window_size=window_size,
            offset=draw(integers(min_value=0, max_value=window_size)),
        )

    return _window_tokenizer()


def random_tokenizers() -> SearchStrategy[RandomTokenizer]:
    """Sample window tokenizers."""

    @composite
    def _random_tokenizer(draw: DrawFn) -> RandomTokenizer:
        min_length = draw(integers(min_value=1))
        max_length = draw(integers(min_value=min_length))
        seed = draw(floats() | text() | none())

        return RandomTokenizer(min_length=min_length, max_length=max_length, seed=seed)

    return _random_tokenizer()
