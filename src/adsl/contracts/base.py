from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    """Base for every contract: unknown fields and NaN/inf are rejected."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
