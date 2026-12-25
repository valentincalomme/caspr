"""Tests of writing tokens out and reading them back."""

import json

import pytest

from caspr.core.serialize import deserialize, serialize
from caspr.core.tokens import Token

GERMANIC = Token(family="germanic").part_of(family="indo_european")
DUTCH = Token(language="dutch").similar_to(language="german", weight=0.8).has_property(GERMANIC, polarity=0.5)


@pytest.mark.spec("SERIALIZE-1", "SERIALIZE-4")
def test_features_are_written_up_to_a_depth() -> None:
    """Indo-European is two levels away from Dutch."""
    german = {"role": "similar_to", "token": "language:german", "weight": 0.8}
    germanic = {"role": "has_property", "token": "family:germanic", "polarity": 0.5}
    root = {"role": "part_of", "token": "family:indo_european"}
    assert serialize(DUTCH, levels=0) == {"token": "language:dutch"}
    assert serialize(DUTCH, levels=1) == {"token": "language:dutch", "features": [german, germanic]}
    assert serialize(DUTCH, levels=2) == {
        "token": "language:dutch",
        "features": [german, {**germanic, "features": [root]}],
    }


@pytest.mark.spec("SERIALIZE-2", "SERIALIZE-3")
def test_a_token_survives_json() -> None:
    """More levels than there are make no difference. Too few give a token with less in it."""
    assert deserialize(json.loads(json.dumps(serialize(DUTCH, levels=2)))) == DUTCH
    assert deserialize(serialize(DUTCH, levels=9)) == DUTCH
    assert deserialize(serialize(DUTCH, levels=0)) == Token(language="dutch")
