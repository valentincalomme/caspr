from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Annotation(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", validate_default=True
    )


class Item(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", validate_default=True
    )

    key: str
    text: str
    tags: tuple[str, ...]


class Bundle(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", validate_default=True
    )

    items: Annotated[tuple[Item, ...], Field(min_length=1)]
    tags: tuple[str, ...]
