"""Towards a more natural understanding of language."""

from importlib.metadata import version

from .data import Feature, Token

__all__ = ("Feature", "Token")

__version__ = version(__name__)
