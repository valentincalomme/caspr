"""Towards a more natural understanding of language."""

from beartype import BeartypeConf
from beartype.claw import beartype_all, beartype_this_package

beartype_this_package()
beartype_all(conf=BeartypeConf(violation_type=RuntimeError))

__version__ = "0.0.3"
