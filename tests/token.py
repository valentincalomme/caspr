"""General unit tests related to Token objects."""

from collections.abc import Set

from hypothesis import given
from hypothesis.strategies import integers, sampled_from, sets

from caspr.token import Feature, Token
from tests.strategies.token import features, keys, tokens, values


@given(sets(sampled_from(tuple(Token.model_fields))))
def test_default_constructor(fields: Set[str]) -> None:
    """Ensure the default constructor for Token works in all configuration."""
    token = Token(**dict.fromkeys(fields))

    assert all(
        getattr(token, name)
        == Token.model_fields[name].get_default(call_default_factory=True)
        for name in Token.model_fields
    )


@given(tokens())
def test_signature(token: Token) -> None:
    """Ensure that signature's implementation returns the key, then the value."""
    assert token.signature == (token.key, token.value)


@given(key=keys(), value=values(), features=sets(features()))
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


@given(token=tokens(), features=sets(features()))
def test_augmentation_is_idempotent(token: Token, features: Set[Feature]) -> None:
    """Adding the same features twice should not modify the object."""
    augmented = token.augment(features)
    augmented_again = augmented.augment(features)

    assert augmented is not token
    assert augmented is not augmented_again
    assert augmented == augmented_again


@given(token=tokens(), features=sets(features()))
def test_augment_keeps_existing_features(token: Token, features: Set[Feature]) -> None:
    """Ensure that when augmenting a token, the existing features remain."""
    augmented = token.augment(features)

    assert augmented is not token

    assert len(augmented.features) >= len(token.features)
    assert len(augmented.features) <= len(features) + len(token.features)
    assert all(feature in augmented.features for feature in token.features)


@given(token=tokens())
def test_non_negative_token_depth(token: Token) -> None:
    """Checks that tokens never have negative depth."""
    assert token.depth >= 0


@given(token=tokens(), depth=integers())
def test_prune_token(token: Token, depth: int) -> None:
    """Ensure that tokens get pruned to the correct depth."""
    pruned = token.prune(depth)
    depth = max(0, depth)

    assert token is not pruned
    """A pruned token must be a new instance, even if the content hasn't changed."""

    assert pruned.depth >= 0
    """A token's depth must always be positive, even after pruning."""

    assert pruned.depth <= depth
    """The pruned token's depth must always be within the desired depth."""

    if depth < token.depth:
        """If the desired depth is lower than the token's ..."""

        assert pruned.depth == depth
        """ .. it must be pruned exactly to the desired depth."""

        assert pruned != token
        """ .. its content must be different than before."""

    if token.depth <= depth:
        """If the token is already within the desired depth ..."""
        assert pruned == token
        """ .. its content must remain the same, even if it's a new instance."""
