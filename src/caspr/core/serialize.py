"""Writes a token out in full, as plain data that fits in JSON, and reads it back.

Spec: specs/core/serialize.md
"""

from typing import NotRequired, TypedDict

from caspr.core.tokens import Feature, Token, Weighted


class WrittenToken(TypedDict):
    """A token by name, and its features if it has any."""

    token: str
    features: NotRequired[list[WrittenFeature]]


class WrittenFeature(WrittenToken):
    """The token that a feature points to, with its role. A polarity or a weight of 1 is left out."""

    role: str
    polarity: NotRequired[float]
    weight: NotRequired[float]


def serialize(token: Token, *, levels: int) -> WrittenToken:
    """Write the features of a token inside it, theirs inside those, and so on, up to this many levels."""
    written = WrittenToken(token=str(token))
    if levels > 0 and token.features:
        written["features"] = [_write(feature, weight, levels=levels - 1) for feature, weight in token.features]
    return written


def deserialize(written: WrittenToken) -> Token:
    """Make the token again, with everything that was written."""
    return Token(written["token"], features=[_read(feature) for feature in written.get("features", ())])


def _write(feature: Feature, weight: float, *, levels: int) -> WrittenFeature:
    target = serialize(feature.token, levels=levels)
    written = WrittenFeature(role=feature.role.value, token=target["token"])
    if feature.polarity != 1:
        written["polarity"] = feature.polarity
    if weight != 1:
        written["weight"] = weight
    if "features" in target:
        written["features"] = target["features"]
    return written


def _read(written: WrittenFeature) -> Weighted:
    role = Token(role=written["role"])
    feature = Feature(deserialize(written), role=role, polarity=written.get("polarity", 1.0))
    return Weighted(feature, written.get("weight", 1.0))
