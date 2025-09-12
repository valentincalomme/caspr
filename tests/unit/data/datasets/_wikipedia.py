from hypothesis import given, settings
from hypothesis import strategies as st

from caspr.data.datasets import Wikipedia


@settings(max_examples=5, deadline=None)
@given(language=st.sampled_from(list(Wikipedia.supported_languages())))
def test_initialize(language: str) -> None:
    dataset = Wikipedia(language=language)

    first_sample = dataset.sample()
    second_sample = dataset.sample()

    assert first_sample != ""
    assert second_sample != ""
    assert first_sample != second_sample

    assert "Wikipedia" in repr(dataset)
    assert language in repr(dataset)
