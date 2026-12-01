"""Configuration for local conformal query classification plus Jev escalation."""

from pydantic import BaseModel, ConfigDict, Field


class ClassifierSettings(BaseModel):
    """Legal intent classification thresholds, conformal quantile, keyword rules."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    similarity_threshold: float = Field(ge=0.0, le=1.0)
    conformal_quantile: float = Field(default=0.42, ge=0.0, le=1.0)
    jev_escalation_only: bool = False
    prototypes: dict[str, tuple[str, ...]]
    keywords: dict[str, tuple[str, ...]]
    jev_api_key: str | None = Field(default=None, repr=False, exclude=True)
    jev_model: str = Field(default="jev-latest", min_length=1)
    jev_timeout_seconds: float = Field(default=3.0, gt=0, le=60)
    jev_min_confidence: float = Field(default=0.7, ge=0, le=1)
