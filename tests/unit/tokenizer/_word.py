import itertools

from hypothesis import given
from hypothesis import strategies as st

from caspr.tokenizer import WordTokenizer


@given(tokenizer=st.just(WordTokenizer()), text=st.text(st.characters(), min_size=1))
def test_word_tokenizer(tokenizer: WordTokenizer, text: str) -> None:
    """Ensures that tokens don't contain whitespaces or are individual whitespaces."""
    for token, next_token in itertools.pairwise(tokenizer(text)):
        # an alphanumeric token may not be followed by another alphanumeric token
        assert not (token.value.isalnum() and next_token.value.isalnum())

        if token.value.isspace():
            assert len(token.value) == 1
        else:
            assert all(not char.isspace() for char in token.value)
