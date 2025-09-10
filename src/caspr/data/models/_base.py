from pydantic import BaseModel, ConfigDict


class CASPrBaseModel(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", validate_default=True
    )
