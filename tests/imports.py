"""Sanity check ensuring that the main package can be imported."""

import importlib

import pytest


@pytest.mark.parametrize("pkg_name", ["caspr"])
def test_import_packages(pkg_name: str) -> None:
    """Checks a few common imports."""
    importlib.import_module(pkg_name)
