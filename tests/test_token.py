import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from caspr.enums import TokenKey
from caspr.token import Feature, Token


@pytest.mark.parametrize("token_class", [Token, Feature])
@pytest.mark.parametrize("is_abstract", [True, False])
class TestSimpleTokenInitialization:
    """Simple tests related to the use of Token objects (e.g. Token & Feature)."""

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
            pytest.param(TokenKey.CHARACTER, id="Enum value"),
            pytest.param("해는 동쪽에서 뜹니다.", id="Korean characters"),
            pytest.param("सूरज पूर्व से उगता है।", id="Hindi characters"),
            pytest.param("太陽は東から昇ります。", id="Japanese characters"),
            pytest.param("太阳从东方升起。", id="Chinese characters"),
            pytest.param("Ο ήλιος ανατέλλει από την ανατολή.", id="Greek characters"),
            pytest.param("تشرق الشمس من الشرق.", id="Arabic characters"),
        ],
    )
    def test_simple_init(
        self, token_class: type[Token], key_or_value: str, *, is_abstract: bool
    ) -> None:
        """Simply check that we can initialize Token objects with the bare minimum.

        - Input values shouldn't be modified during initialization.
        - Token objects should be hashable even if nested
        - Token should be serializable as dictionary and json
        """
        token = token_class(
            key=key_or_value,
            value=key_or_value,
            is_abstract=is_abstract,
        )

        # Values should remain as-is
        assert token.key == key_or_value
        assert token.value == key_or_value

        assert len(token.features) == 0
        assert token.length >= 0
        assert token.model_dump()
        assert token == token_class(**token.model_dump())
        assert token.model_dump_json()
        assert token == token_class.model_validate_json(token.model_dump_json())

    @given(key_or_value=st.text(min_size=1, max_size=255))
    def test_simple_init_hypothesis(
        self, token_class: type[Token], key_or_value: str, *, is_abstract: bool
    ) -> None:
        """Use hypothesis to validate token initialization."""
        self.test_simple_init(token_class, key_or_value, is_abstract=is_abstract)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            pytest.param("", "empty key", id="empty key"),
            pytest.param("empty value", "", id="empty value"),
            pytest.param("A" * 300, "A", id="Key too long"),
            pytest.param("A", "A" * 300, id="Value too long"),
        ],
    )
    def test_init_failure(
        self, token_class: type[Token], key: str, value: str, *, is_abstract: bool
    ) -> None:
        """Checks that invalid initialization of a token object indeed fails."""
        with pytest.raises(ValidationError):
            token_class(key=key, value=value, is_abstract=is_abstract)


class TestToken:
    """Tests related to the use of token objects."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param("Hello", 5, id="Simple word"),
            pytest.param(" ", 1, id="Whitespace"),
            pytest.param("\t", 1, id="tab character"),
            pytest.param("👻", 1, id="emoji"),
        ],
    )
    def test_length_not_abstract(self, value: str, expected: int) -> None:
        """Ensure that the token length of a non-abstact token is computed properly."""
        assert Token(key="+", value=value, is_abstract=False).length == expected

    @given(value=st.text(min_size=1, max_size=255))
    def test_length_not_abstract_hypothesis(self, value: str) -> None:
        """Hypothesis scenario for the length test."""
        self.test_length_not_abstract(value=value, expected=len(value))

    @given(value=st.text(min_size=1, max_size=255))
    def test_length_abstract(self, value: str) -> None:
        """Abstract tokens should always have length zero."""
        assert Token(key="+", value=value, is_abstract=True).length == 0


class TestFeature:
    """Simple tests related to the use of Feature tokens."""

    @pytest.mark.parametrize("has_feature", [True, False])
    @pytest.mark.parametrize("is_abstract", [True, False])
    @given(
        value=st.text(min_size=1, max_size=255),
        weight=st.floats(min_value=0, allow_infinity=False, allow_nan=False),
    )
    def test_initialization(
        self,
        value: str,
        weight: float,
        *,
        is_abstract: bool,
        has_feature: bool,
    ) -> None:
        """Check various initializations and make sure they do not break."""
        feature = Feature(
            key=value,
            value=value,
            is_abstract=is_abstract,
            weight=weight,
            features=[
                Feature(
                    key=value,
                    value=value,
                    is_abstract=is_abstract,
                    weight=weight,
                    features=[],
                )
            ]
            * has_feature,
        )

        # Values should remain as-is
        assert feature.key == value
        assert feature.value == value
        assert feature.is_abstract == is_abstract
        assert feature.weight == weight

        assert len(feature.features) == int(has_feature)
        assert feature.length >= 0
        assert feature.model_dump()
        assert feature == Feature.model_validate(feature.model_dump())
        assert feature.model_dump_json()
        assert feature == Feature.model_validate_json(feature.model_dump_json())

    # check feature specific initialization (i.e. name, and weight)
    # check behaviour when token is fed with duplicate features
    # check behaviour when token is fed with no features
    # check behaviour when token is fed with zero-weighted features
