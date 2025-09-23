from hypothesis import given, settings
from hypothesis import strategies as st

from caspr.data.datasets import Wikipedia


@settings(max_examples=5, deadline=None)
@given(language=st.sampled_from(list(Wikipedia.supported_languages())))
def test_initialize(language: str) -> None:
    Wikipedia(language=language)
