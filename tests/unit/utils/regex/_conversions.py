import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.utils.regex import camel_to_snake


@pytest.mark.parametrize(
    ("text", "expected"),
    [("CamelCase", "camel_case")],
)
def test_camel_to_snake(text: str, expected: str) -> None:
    assert camel_to_snake(text) == expected


@given(st.text())
def test_camel_to_snake_validity(text: str) -> None:
    """Check general validity of the conversion, including data loss and idempotence."""
    snake_case = camel_to_snake(text)

    # snake case strings must be all lowercase
    assert snake_case.lower() == snake_case
    # they all may not contain leading or trailing whitespaces
    assert snake_case.strip() == snake_case

    # converting to snake case may not shorten the string
    assert len(snake_case) >= len(text.strip())

    # if anything, the length must be exactly the old length + how many more underscores
    # there are in the new string
    old_n_underscores = text.count("_")
    new_n_underscores = snake_case.count("_")

    assert len(snake_case) == len(text.strip()) + new_n_underscores - old_n_underscores

    new_snake_case = camel_to_snake(snake_case)

    # and check that the method is indeed idempotent
    assert new_snake_case == snake_case
