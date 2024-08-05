from typing import Annotated

from annotated_types import Ge, MinLen

StrictlyPositiveInteger = Annotated[int, Ge(1)]
"""A strictly positive integer (i.e. >= 1)"""

PositiveInteger = Annotated[int, Ge(0)]
"""A positive integer (i.e. >= 0)"""

NonEmptyString = Annotated[str, MinLen(1)]
"""A non-empty string, e.g. != ''."""
