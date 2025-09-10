"""Towards a more natural understanding of language."""

from importlib.metadata import version

from beartype import BeartypeConf
from beartype.claw import beartype_all, beartype_this_package

from .data import Feature, Token

__all__ = ("Feature", "Token")

__version__ = version(__name__)

beartype_this_package()
beartype_all(conf=BeartypeConf(violation_type=RuntimeError))
