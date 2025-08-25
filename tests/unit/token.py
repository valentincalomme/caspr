"""General unit tests related to Token objects."""

import itertools
from collections.abc import Set

from hypothesis import given
from hypothesis import strategies as st

from caspr.token import Feature, Token
from tests.strategies.token import features, keys, tokens, values


def test_default_constructor() -> None:
    """Ensure the default constructor for Token works in all configuration."""
    for r in range(len(Token.model_fields) + 1):
        for fields in itertools.combinations(Token.model_fields, r=r):
            token = Token(**dict.fromkeys(fields))

            assert all(
                getattr(token, name)
                == Token.model_fields[name].get_default(call_default_factory=True)
                for name in Token.model_fields
            )


def test_signature() -> None:
    """Ensure that signature's implementation returns the key, then the value."""
    token = Token()
    assert token.signature == (token.key, token.value)


@given(key=keys(), value=values(), features=st.sets(features()))
def test_token_signatures(value: str, key: str, features: Set[Feature]) -> None:
    """Test various constructor signatures."""
    token = Token(key=key, value=value, features=features)

    assert token.key == key
    assert token.value == value
    assert token.features == features


@given(token=tokens())
def test_token_is_hashable(token: Token) -> None:
    """Checks that token instances are hashable and that the hash is deterministic."""
    assert hash(token)
    assert hash(token) == hash(token)


@given(token=tokens())
def test_equality_happens_by_value(token: Token) -> None:
    """Checks that different tokens are considered equal if their values are equal."""
    other = Token(key=token.key, value=token.value, features=token.features)

    assert other == token
    assert hash(other) == hash(token)
    assert other is not token, "Token instances should be instinct, even if equal."

    assert token.value == other.value
    assert token.key == other.key
    assert token.features == other.features


@given(token=tokens(), features=st.sets(features()))
def test_augmentation_is_idempotent(token: Token, features: Set[Feature]) -> None:
    """Adding the same features twice should not modify the object."""
    augmented = token.augment(features)
    augmented_again = augmented.augment(features)

    assert augmented is not token

    assert len(augmented.features) >= len(token.features)
    assert len(augmented.features) <= len(features) + len(token.features)
    assert all(feature in augmented.features for feature in token.features)

    assert augmented is not augmented_again
    assert augmented == augmented_again


@given(token=tokens())
def test_non_negative_token_depth(token: Token) -> None:
    """Checks that tokens never have negative depth."""
    assert token.depth >= 0
    assert token.prune().depth == 0


@given(token=tokens(), depth=st.integers())
def test_prune_token(token: Token, depth: int) -> None:
    """Ensure that tokens get pruned to the correct depth."""
    pruned = token.prune(depth)
    depth = max(0, depth)  # if depth is negative, it defaults to 0

    assert token is not pruned, "pruned tokens must be new instances"
    assert pruned.depth >= 0, "A token's depth must always be positive"
    assert pruned.depth <= depth, "A pruned token's depth may not be larger"

    if depth < token.depth:
        """If the desired depth is lower than the token's ..."""
        assert pruned.depth == depth, "pruned token's depth must be the specified depth"
        assert pruned != token, "the pruned token's content must differ"

    if token.depth <= depth:
        """If the token is already within the desired depth ..."""
        assert pruned == token, "pruned token's content must be identical"
