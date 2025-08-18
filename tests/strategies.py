"""Hypothesis strategies with custom CASPr objects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict, Unpack

from hypothesis import strategies as st

from caspr.token import Feature, Token

if TYPE_CHECKING:
    from collections.abc import Collection

    from hypothesis.strategies import SearchStrategy


class TextArgs(TypedDict, total=False):
    """Arguments to pass to modify the behaviour of 'st.text'."""

    alphabet: Collection[str] | SearchStrategy[str]
    min_size: int
    max_size: int | None


class FloatsArgs(TypedDict, total=False):
    """Arguments to pass to modify the behaviour of 'st.floats'."""

    min_value: float | None
    max_value: float | None
    allow_nan: bool | None
    allow_infinity: bool | None
    allow_subnormal: bool | None
    width: Literal[16, 32, 64]
    exclude_min: bool
    exclude_max: bool


class StratArgs(TypedDict, total=False):
    """Arguments to pass to modify how tokens are generated."""

    key: TextArgs
    value: TextArgs
    name: TextArgs
    weight: FloatsArgs


def tokens(
    *,
    token_type: type[Token] = Token,
    max_depth: int = 2,
    max_features: int = 3,
    **kwargs: Unpack[StratArgs],
) -> SearchStrategy[Token]:
    """Generate Tokens with nested Features up to max_depth."""
    if max_depth < 0:
        msg = "Max depth must be positive."
        raise ValueError(msg)

    value_strat = st.text(**kwargs.get("value", {}))
    key_strat = st.text(**kwargs.get("key", {}))

    @st.composite
    def _token(draw: st.DrawFn, depth: int, max_features: int) -> Token:
        value = draw(value_strat)
        key = draw(key_strat)

        frozen = token_type.frozen_fields()

        if depth == 0:
            return token_type(
                value=value if "value" not in frozen else None,
                key=key if "key" not in frozen else None,
                features=set() if "features" not in frozen else None,
            )

        feat = features(max_depth=depth - 1, max_features=max_features, **kwargs)

        return token_type(
            value=value if "value" not in frozen else None,
            key=key if "key" not in frozen else None,
            features=draw(st.sets(feat, max_size=max_features))
            if "features" not in frozen
            else None,
        )

    return _token(depth=max_depth, max_features=max_features)


def features(
    feature_type: type[Feature] = Feature,
    max_depth: int = 1,
    max_features: int = 1,
    **kwargs: Unpack[StratArgs],
) -> SearchStrategy[Feature]:
    """Generate Features that reference a provided Token strategy."""
    name = st.text(**kwargs.get("name", {}))
    weight = st.floats(**kwargs.get("weight", {}))
    token = tokens(max_depth=max_depth, max_features=max_features)

    @st.composite
    def _feature(draw: st.DrawFn) -> Feature:
        frozen = feature_type.frozen_fields()
        return feature_type(
            name=draw(name) if "name" not in frozen else None,
            weight=draw(weight) if "weight" not in frozen else None,
            token=draw(token) if "token" not in frozen else None,
        )

    return _feature()


def keys() -> st.SearchStrategy[str]:
    """Strategy to generate `key` argument for tokens."""
    return st.text() | st.just("")


def values() -> st.SearchStrategy[str]:
    """Strategy to generate `value` argument for tokens."""
    return st.text() | st.just("")


def names() -> st.SearchStrategy[str]:
    """Strategy to generate `name` argument for features."""
    return st.text() | st.just("")


def weights() -> st.SearchStrategy[float]:
    """Strategy to generate `weight` argument for features."""
    return st.floats() | st.just(1.0) | st.just(0.0) | st.just(-1.0)
