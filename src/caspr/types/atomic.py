from typing import Annotated

from pydantic import Field

StrictlyPositiveInteger = Annotated[int, Field(ge=1)]
"""A strictly positive integer (i.e. >= 1)"""

PositiveInteger = Annotated[int, Field(ge=0)]
"""A positive integer (i.e. >= 0)"""
