"""Unit tests meant to run fast and validate single behaviours individually."""

from packaging.version import Version, parse

import caspr


def test_version() -> None:
    """Ensures the package version is valid and not a legacy version string."""
    assert parse(caspr.__version__) != Version("0.0.0")
