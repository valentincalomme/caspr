"""Parameter sets of common hypothesis strategies as typed dictionaries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict

if TYPE_CHECKING:
    from collections.abc import Collection

    from hypothesis.strategies import SearchStrategy


class TextArgs(TypedDict, total=False):
    """Arguments to pass to modify the behaviour of 'st.text'."""

    alphabet: Collection[str] | SearchStrategy[str]
    min_size: int
    max_size: int | None


class IntegersArgs(TypedDict, total=False):
    """Arguments to pass to modify the behaviour of 'st.text'."""

    min_value: int | None
    max_value: int | None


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
