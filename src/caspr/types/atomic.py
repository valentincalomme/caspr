from typing import Annotated

from pydantic import Field

StrictlyPositiveInteger = Annotated[int, Field(ge=1)]
"""A strictly positive integer (i.e. >= 1)"""
