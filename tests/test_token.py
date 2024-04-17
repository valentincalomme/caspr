from collections.abc import Collection, Hashable

import pytest
from pydantic import ValidationError

from caspr.token import Feature, Token


class TestToken:
    """Simple tests related to the use of Token objects."""

    @pytest.mark.parametrize(
        ("key", "value", "features"),
        [
            pytest.param("Hello", "World", [], id="simple example"),
            pytest.param("🤓", "✅", [], id="emojis"),
            pytest.param("X", "X", [], id="identical key and value"),
            pytest.param(
                "X",
                "X",
                [Feature(key="Y", value=Token(key="Z", value="Y"))],
                id="example with single feature",
            ),
            pytest.param(
                "X",
                "X",
                [
                    Feature(
                        key="Y",
                        value=Token(
                            key="Y",
                            value="Y",
                            features=[
                                Feature(key="Z", value=Token(key="Z", value="Z"))
                            ],
                        ),
                    )
                ],
                id="example with nested features",
            ),
            pytest.param(
                "X",
                "X",
                frozenset(
                    [
                        Feature(key="X", value=Token(key="X", value="Y")),
                        Feature(key="X", value=Token(key="Y", value="X")),
                    ]
                ),
                id="example with multiple features",
            ),
        ],
    )
    def test_init(self, key: str, value: str, features: Collection[Feature]) -> None:
        """Ensures that we can initialize token objects as expected.

        - Input values shouldn't be modified during initialization.
        - Token objects should be hashable even if nested.
        - Token should be serializable as dictionary and json
        """
        token = Token(key=key, value=value, features=features)

        assert token is not None
        assert token.key == key
        assert token.value == value
        assert token.features == frozenset(features)
        assert isinstance(token, Hashable)

    @pytest.mark.parametrize(
        ("key", "value", "features"),
        [
            pytest.param("", "empty key", [], id="empty key"),
            pytest.param("empty value", "", [], id="empty value"),
        ],
    )
    def test_init_failure(
        self, key: str, value: str, features: Collection[Feature]
    ) -> None:
        """Checks that invalid initialization of a token object indeed fails."""
        with pytest.raises(ValidationError):
            Token(key=key, value=value, features=features)


class TestFeature:
    """Simple tests related to the use of Feature objects."""

    @pytest.mark.parametrize(
        ("key", "value", "weight"),
        [
            pytest.param("A", Token(key="A", value="B"), 1.0, id="simple scenario"),
            pytest.param("A", Token(key="A", value="B"), 0.0, id="0.0 weight scenario"),
            pytest.param(
                "hello",
                Token(key="A", value="B"),
                0.5,
                id="simple weighted scenario",
            ),
            pytest.param(
                "hello",
                Token(key="A", value="B"),
                1 / 3,
                id="weight is a fraction",
            ),
        ],
    )
    def test_init(self, key: str, value: Token, weight: float) -> None:
        """Ensures that we can initialize token objects as expected.

        - Input values shouldn't be modified during initialization.
        - Token objects should be hashable even if nested.
        """
        feature = Feature(key=key, value=value, weight=weight)

        assert feature is not None
        assert feature.key == key
        assert feature.value == value
        assert feature.weight == weight
        assert isinstance(feature, Hashable)

    @pytest.mark.parametrize(
        ("key", "weight"),
        [
            pytest.param("", 1.0, id="empty key"),
            pytest.param("key", -1.0, id="negative weight"),
            pytest.param("key", 2.0, id="weight larger than 1.0"),
            pytest.param("key", "1.0", id="weight not a strict float - str"),
            pytest.param("key", True, id="weight not a strict float - True"),
            pytest.param("key", False, id="weight not a strict float - True"),
        ],
    )
    def test_init_feature_failure(
        self,
        key: str,
        weight: float,
    ) -> None:
        """Checks that invalid initialization of a token object indeed fails."""
        with pytest.raises(ValidationError):
            Feature(key=key, value=Token(key="hello", value="world"), weight=weight)

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            # Valid scenarios
            pytest.param(
                Token(key="X", value="X"),
                Token(key="X", value="X"),
                id="valid without features",
            ),
            pytest.param(
                Token(key="X", value="X", features=[]),
                Token(key="X", value="X"),
                id="valid with explicit empty features",
            ),
            pytest.param(
                Token(
                    key="X",
                    value="X",
                    features=[Feature(key="X", value=Token(key="X", value="X"))],
                ),
                Token(
                    key="X",
                    value="X",
                    features=[Feature(key="X", value=Token(key="X", value="X"))],
                ),
                id="valid with features",
            ),
            pytest.param(
                Token(
                    key="X",
                    value="X",
                    features=[
                        Feature(key="Z", value=Token(key="X", value="X")),
                        Feature(key="X", value=Token(key="Y", value="Y")),
                    ],
                ),
                Token(
                    key="X",
                    value="X",
                    features=[
                        Feature(key="Z", value=Token(key="X", value="X")),
                        Feature(key="X", value=Token(key="Y", value="Y")),
                    ],
                ),
                id="valid with multiple features",
            ),
            pytest.param(
                Token(
                    key="X",
                    value="X",
                    features=[
                        Feature(key="X", value=Token(key="X", value="X")),
                        Feature(key="Y", value=Token(key="Y", value="Y")),
                    ],
                ),
                Token(
                    key="X",
                    value="X",
                    features=[
                        Feature(key="Y", value=Token(key="Y", value="Y")),
                        Feature(key="X", value=Token(key="X", value="X")),
                    ],
                ),
                id="valid with identical unordered features",
            ),
            pytest.param(
                Token(key="🤓", value="✅"),
                Token(key="🤓", value="✅"),
                id="emojis",
            ),
            pytest.param(
                Token(key=" ", value="should work"),
                Token(key=" ", value="should work"),
                id="whitespace",
            ),
            pytest.param(
                Token(key=r"\s", value="should work"),
                Token(key=r"\s", value="should work"),
                id=r"whitespace (\s)",
            ),
            # Expected failures
            pytest.param(
                Token(key="X", value="X"),
                Token(key="Y", value="Y"),
                id="invalid without features",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(key="X", value="X"),
                Token(key="x", value="x"),
                id="equality must be case sensitive",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(key="X", value="X"),
                Token(key="X", value="Y"),
                id="same keys, different values, no features",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(key=" X ", value="X"),
                Token(key="X", value="X"),
                id="no whitespace trimming (leading)",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(key="X ", value="X"),
                Token(key="X", value="X"),
                id="no whitespace trimming (trailing)",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(key="X", value="X"),
                Token(key="Y", value="X"),
                id="different keys, same values, no features",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(
                    key="X",
                    value="X",
                    features=[Feature(key="X", value=Token(key="X", value="X"))],
                ),
                Token(
                    key="X",
                    value="X",
                    features=[Feature(key="X", value=Token(key="X", value="Y"))],
                ),
                id="same keys and values, but different features",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(key=r"\s", value="X"),
                Token(key=r" ", value="X"),
                id=r"invalid (whitespace vs \s)",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(key=r"\s", value="X"),
                Token(key=r"\t", value="X"),
                id=r"invalid (\t vs \s)",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
            pytest.param(
                Token(key="🤓", value="✅"),
                Token(key="🤓", value="❌"),
                id="different emojis",
                marks=pytest.mark.xfail(raises=AssertionError),
            ),
        ],
    )
    def test_equal(self, a: Token, b: Token) -> None:
        """Ensures that tokens can be compared.

        Tokens can only be considered equal if all of their fields are equal.
        """
        assert a == b
        assert a.key == b.key
        assert a.value == b.value
        assert a.features == b.features
        assert hash(a) == hash(b)
        assert a.features == b.features
        assert hash(a) == hash(b)
        assert hash(a) == hash(b)
        assert hash(a) == hash(b)
        assert hash(a) == hash(b)
        assert hash(a) == hash(b)
