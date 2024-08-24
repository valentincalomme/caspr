import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from caspr.enums import TokenType
from caspr.token import SpanToken, Token


def _validate_token_is_serializable(token: Token) -> None:
    """Validate that a token can be serialized as expected."""
    dumped_model = token.model_dump()
    assert token == Token.model_validate(dumped_model)
    json_dumped_model = token.model_dump_json()
    assert token == Token.model_validate_json(json_dumped_model)


class TestSimpleTokenInitialization:
    """Simple tests related to the use of Token objects (e.g. Token & Feature)."""

    @staticmethod
    @pytest.mark.parametrize("is_abstract", [True, False])
    @pytest.mark.parametrize("add_feature", [True, False])
    @pytest.mark.parametrize(
        "key_or_value",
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
            pytest.param(TokenType.CHARACTER, id="Enum value"),
            pytest.param("해는 동쪽에서 뜹니다.", id="Korean characters"),
            pytest.param("सूरज पूर्व से उगता है।", id="Hindi characters"),
            pytest.param("太陽は東から昇ります。", id="Japanese characters"),
            pytest.param("太阳从东方升起。", id="Chinese characters"),
            pytest.param("Ο ήλιος ανατέλλει από την ανατολή.", id="Greek characters"),  # noqa:RUF001
            pytest.param("تشرق الشمس من الشرق.", id="Arabic characters"),
        ],
    )
    def test_simple_init(
        key_or_value: str,
        *,
        is_abstract: bool,
        add_feature: bool,
    ) -> None:
        """Simply check that we can initialize Token objects with the bare minimum.

        - Input values shouldn't be modified during initialization.
        - Token objects should be hashable even if nested
        - Token should be serializable as dictionary and json
        """
        token = Token(
            key=key_or_value,
            value=key_or_value,
            is_abstract=is_abstract,
            features=[
                Token(
                    key=key_or_value,
                    value=key_or_value,
                    is_abstract=is_abstract,
                    features=[
                        Token(
                            key=key_or_value,
                            value=key_or_value,
                            is_abstract=is_abstract,
                            features=[],
                        ).to_feature(),
                    ],
                ).to_feature(),
            ]
            * add_feature,
        )

        # Values should remain as-is
        assert token.key == key_or_value
        assert token.value == key_or_value
        assert token.is_abstract == is_abstract

        assert len(token.features) == int(add_feature)
        assert token.length >= 0

        _validate_token_is_serializable(token)

    @pytest.mark.parametrize("is_abstract", [True, False])
    @pytest.mark.parametrize("add_feature", [True, False])
    @given(key_or_value=st.text(min_size=1, max_size=255))
    def test_simple_init_hypothesis(
        self,
        key_or_value: str,
        *,
        is_abstract: bool,
        add_feature: bool,
    ) -> None:
        """Use hypothesis to validate token initialization."""
        self.test_simple_init(
            key_or_value,
            is_abstract=is_abstract,
            add_feature=add_feature,
        )

    @staticmethod
    @pytest.mark.parametrize("is_abstract", [True, False])
    @pytest.mark.parametrize(
        ("key", "value"),
        [
            pytest.param("", "empty key", id="empty key"),
            pytest.param("empty value", "", id="empty value"),
            pytest.param("A" * 300, "A", id="Key too long"),
            pytest.param("A", "A" * 300, id="Value too long"),
        ],
    )
    def test_init_failure(key: str, value: str, *, is_abstract: bool) -> None:
        """Checks that invalid initialization of a token object indeed fails."""
        with pytest.raises(ValidationError):
            Token(key=key, value=value, is_abstract=is_abstract)

    @staticmethod
    @pytest.mark.parametrize("is_abstract", [True, False])
    @pytest.mark.parametrize(
        ("weight", "name"),
        [
            pytest.param(-0.1, "Valid name", id="Invalid weight"),
            pytest.param(0.0, "", id="Invalid name"),
            pytest.param(-10e6, "", id="Invalid weight and name"),
            pytest.param(1.0, "A" * 300, id="Name too long"),
        ],
    )
    @given(key_or_value=st.text(min_size=1, max_size=255))
    def test_init_failure_bad_feature(
        key_or_value: str,
        weight: float,
        name: str,
        *,
        is_abstract: bool,
    ) -> None:
        """Checks that invalid initialization of a token object indeed fails."""
        token = Token(key=key_or_value, value=key_or_value, is_abstract=is_abstract)
        with pytest.raises(ValidationError):
            Token(
                key=key_or_value,
                value=key_or_value,
                features=[token.to_feature(name=name, weight=weight)],
            )

    @staticmethod
    @given(value=st.text(min_size=1, max_size=255))
    def test_initialize_span_token(value: str) -> None:
        """Ensure that we can generate span tokens."""
        token = SpanToken(value=value)

        assert token.length >= 0
        _validate_token_is_serializable(token)


class TestTokenLength:
    """Tests related to the use of token objects."""

    @staticmethod
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param("Hello", 5, id="Simple word"),
            pytest.param(" ", 1, id="Whitespace"),
            pytest.param("\t", 1, id="tab character"),
            pytest.param("👻", 1, id="emoji"),
        ],
    )
    def test_length_not_abstract(value: str, expected: int) -> None:
        """Ensure that the token length of a non-abstact token is computed properly."""
        assert Token(key="+", value=value, is_abstract=False).length == expected

    @given(value=st.text(min_size=1, max_size=255))
    def test_length_not_abstract_hypothesis(self, value: str) -> None:
        """Hypothesis scenario for the length test."""
        self.test_length_not_abstract(value=value, expected=len(value))

    @staticmethod
    @given(value=st.text(min_size=1, max_size=255))
    def test_length_abstract(value: str) -> None:
        """Abstract tokens should always have length zero."""
        assert Token(key="+", value=value, is_abstract=True).length == 0
