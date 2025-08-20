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


DEFAULT_TEXT_ARGS = TextArgs(alphabet=st.characters())
DEFAULT_FLOATS_ARGS = FloatsArgs()

weight_allow_inf_nan = all(
    getattr(meta, "allow_inf_nan", True)
    for meta in Feature.model_fields["weight"].metadata
)

DEFAULT_STRAT_ARGS = StratArgs(
    key=DEFAULT_TEXT_ARGS,
    value=DEFAULT_TEXT_ARGS,
    name=DEFAULT_TEXT_ARGS,
    weight=FloatsArgs(
        allow_nan=weight_allow_inf_nan, allow_infinity=weight_allow_inf_nan
    ),
)


def tokens(
    *,
    token_type: type[Token] = Token,
    max_depth: int = 2,
    max_features: int = 3,
    **kwargs: Unpack[StratArgs],
) -> SearchStrategy[Token]:
    """Generate Tokens with nested Features up to max_depth."""
    kwargs = {**DEFAULT_STRAT_ARGS, **kwargs}

    @st.composite
    def _token(draw: st.DrawFn, depth: int, max_features: int) -> Token:
        return token_type(
            value=draw(values(**kwargs.get("value", {}))),
            key=draw(keys(**kwargs.get("key", {}))),
            features=draw(
                st.sets(
                    features(max_depth=depth - 1, max_features=max_features, **kwargs),
                    max_size=max_features if depth > 0 else 0,
                )
            ),
        )

    return _token(depth=max_depth, max_features=max_features)


def features(
    feature_type: type[Feature] = Feature,
    max_depth: int = 1,
    max_features: int = 1,
    **kwargs: Unpack[StratArgs],
) -> SearchStrategy[Feature]:
    """Generate Features that reference a provided Token strategy."""
    kwargs = {**DEFAULT_STRAT_ARGS, **kwargs}

    @st.composite
    def _feature(draw: st.DrawFn) -> Feature:
        return feature_type(
            name=draw(names(**kwargs.get("name", {}))),
            weight=draw(weights(**kwargs.get("weight", {}))),
            token=draw(tokens(max_depth=max_depth, max_features=max_features)),
        )

    return _feature()


def keys(**kwargs: Unpack[TextArgs]) -> st.SearchStrategy[str]:
    """Strategy to generate `key` argument for tokens."""
    kwargs = {**DEFAULT_STRAT_ARGS.get("key", {}), **kwargs}
    return st.text(**kwargs) | st.sampled_from(Token.model_fields["key"].examples or [])


def values(**kwargs: Unpack[TextArgs]) -> st.SearchStrategy[str]:
    """Strategy to generate `value` argument for tokens."""
    kwargs = {**DEFAULT_STRAT_ARGS.get("value", {}), **kwargs}
    return st.text(**kwargs) | st.sampled_from(
        Token.model_fields["value"].examples or []
    )


def names(**kwargs: Unpack[TextArgs]) -> st.SearchStrategy[str]:
    """Strategy to generate `name` argument for features."""
    kwargs = {**DEFAULT_STRAT_ARGS.get("name", {}), **kwargs}
    return st.text(**kwargs) | st.sampled_from(
        Feature.model_fields["name"].examples or []
    )


def weights(**kwargs: Unpack[FloatsArgs]) -> st.SearchStrategy[float]:
    """Strategy to generate `weight` argument for features."""
    kwargs = {**DEFAULT_STRAT_ARGS.get("weight", {}), **kwargs}
    return st.floats(**kwargs) | st.sampled_from(
        Feature.model_fields["weight"].examples or []
    )
