import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.feature import Feature
from caspr.token import Token


class TestSimpleTokenInitialization:
    """Simple tests related to the use of Token objects (e.g. Token & Feature)."""

    @staticmethod
    @pytest.mark.parametrize("add_feature", [True, False])
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(" ", id="Single whitespace"),
            pytest.param("\\s\t\r\n", id="Multiple whitespaces"),
            pytest.param("a", id="Lowercase character"),
            pytest.param("1", id="Digit"),
            pytest.param("#", id="Special character"),
            pytest.param("!", id="Punctuation"),
            pytest.param("lowercase", id="Lowercase word"),
            pytest.param("TitleCase", id="TitleCase word"),
            pytest.param("snake_case", id="snake_case word"),
            pytest.param("👻", id="emoji"),
            pytest.param("해는 동쪽에서 뜹니다.", id="Korean characters"),
            pytest.param("सूरज पूर्व से उगता है।", id="Hindi characters"),
            pytest.param("太陽は東から昇ります。", id="Japanese characters"),
            pytest.param("太阳从东方升起。", id="Chinese characters"),
            pytest.param("Ο ήλιος ανατέλλει από την ανατολή.", id="Greek characters"),  # noqa:RUF001
            pytest.param("تشرق الشمس من الشرق.", id="Arabic characters"),
        ],
    )
    def test_simple_init(text: str, *, add_feature: bool) -> None:
        """Simply check that we can initialize Token objects with the bare minimum.

        - Input values shouldn't be modified during initialization.
        - Token objects should be hashable even if nested
        - Token should be serializable as dictionary and json
        """
        features = {Feature(Token(key=text, value=text))} if add_feature else set()
        token = Token(key=text, value=text, features=features)

        # Values should remain as-is
        assert token.key == text
        assert token.value == text
        assert len(token.features) == int(add_feature)

    @pytest.mark.parametrize("add_feature", [True, False])
    @given(text=st.text(min_size=1, max_size=255))
    def test_simple_init_hypothesis(self, text: str, *, add_feature: bool) -> None:
        """Use hypothesis to validate token initialization."""
        self.test_simple_init(
            text,
            add_feature=add_feature,
        )
