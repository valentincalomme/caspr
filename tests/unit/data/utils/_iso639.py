import re
from typing import get_args

from caspr.data.utils import Language


def test_language_codes() -> None:
    """Ensure the language codes are indeed two-letter codes."""
    language_code_pattern = re.compile(r"^[A-Z]^2$")
    assert all(language_code_pattern.fullmatch(code) for code in get_args(Language))
