"""Hypothesis strategies with custom CASPr objects."""

from __future__ import annotations

from typing import TypedDict, Unpack

from hypothesis import strategies as st

from caspr.token import Feature, Token
from tests.strategies.args import FloatsArgs, TextArgs


class TokenStratArgs(TypedDict, total=False):
    """Arguments to pass to modify how tokens are generated."""

    key: TextArgs
    value: TextArgs
    role: TextArgs
    polarity: FloatsArgs


DEFAULT_TEXT_ARGS = TextArgs(alphabet=st.characters())
DEFAULT_FLOATS_ARGS = FloatsArgs()

DEFAULT_STRAT_ARGS = TokenStratArgs(
    key=DEFAULT_TEXT_ARGS,
    value=DEFAULT_TEXT_ARGS,
    role=DEFAULT_TEXT_ARGS,
    polarity=FloatsArgs(max_value=1.0, min_value=-1.0),
)


def tokens(
    *,
    token_type: type[Token] = Token,
    max_depth: int = 1,
    max_features: int = 3,
    **kwargs: Unpack[TokenStratArgs],
) -> st.SearchStrategy[Token]:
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
    **kwargs: Unpack[TokenStratArgs],
) -> st.SearchStrategy[Feature]:
    """Generate Features that reference a provided Token strategy."""
    kwargs = {**DEFAULT_STRAT_ARGS, **kwargs}

    @st.composite
    def _feature(draw: st.DrawFn) -> Feature:
        return feature_type(
            role=draw(roles(**kwargs.get("role", {}))),
            polarity=draw(polarities(**kwargs.get("polarity", {}))),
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


def roles(**kwargs: Unpack[TextArgs]) -> st.SearchStrategy[str]:
    """Strategy to generate `role` argument for features."""
    kwargs = {**DEFAULT_STRAT_ARGS.get("role", {}), **kwargs}
    return st.text(**kwargs) | st.sampled_from(
        Feature.model_fields["role"].examples or []
    )


def polarities(**kwargs: Unpack[FloatsArgs]) -> st.SearchStrategy[float]:
    """Strategy to generate `polairty` argument for features."""
    kwargs = {**DEFAULT_STRAT_ARGS.get("polarity", {}), **kwargs}
    return st.floats(**kwargs) | st.sampled_from(
        Feature.model_fields["polarity"].examples or []
    )
