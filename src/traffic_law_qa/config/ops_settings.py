"""Pydantic schemas validating DataOps, MLOps, SRE SLO, OCR operational settings."""

from pydantic import BaseModel, ConfigDict, Field


class DataOpsSettings(BaseModel):
    """TFDV-inspired corpus schema, skew, referential integrity bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    min_law_chunks: int = Field(default=400, ge=1)
    min_decree_chunks: int = Field(default=300, ge=1)
    min_decree_fine_coverage_ratio: float = Field(default=0.40, ge=0.0, le=1.0)
    max_unresolved_reference_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    min_chunk_chars: int = Field(default=20, ge=1)
    max_chunk_chars: int = Field(default=12000, ge=100)


class MlOpsGateSettings(BaseModel):
    """ARES-inspired multi-metric RAG promotion gate with bootstrap CI settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    min_recall_at_5: float = Field(default=0.80, ge=0.0, le=1.0)
    min_mrr_at_5: float = Field(default=0.60, ge=0.0, le=1.0)
    min_ndcg_at_5: float = Field(default=0.65, ge=0.0, le=1.0)
    min_grounding_score: float = Field(default=0.88, ge=0.0, le=1.0)
    max_retrieval_p95_ms: float = Field(default=500.0, gt=0.0)
    bootstrap_resamples: int = Field(default=200, ge=10, le=5000)
    random_seed: int = 42


class SloSettings(BaseModel):
    """Google SRE multi-window, multi-burn-rate SLO plus RAG drift thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    availability_target: float = Field(default=0.99, gt=0.0, lt=1.0)
    latency_target: float = Field(default=0.95, gt=0.0, lt=1.0)
    latency_threshold_ms: float = Field(default=2500.0, gt=0.0)
    long_window_seconds: int = Field(default=3600, ge=60)
    short_window_seconds: int = Field(default=300, ge=10)
    page_burn_rate: float = Field(default=14.4, gt=0.0)
    ticket_burn_rate: float = Field(default=3.0, gt=0.0)
    max_zero_citation_drift_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    max_rate_limited_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    minimum_requests_for_alert: int = Field(default=5, ge=1)


class OpsSettings(BaseModel):
    """Combined DataOps, MLOps, SRE/AIOps operational configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    dataops: DataOpsSettings = Field(default_factory=DataOpsSettings)
    mlops_gate: MlOpsGateSettings = Field(default_factory=MlOpsGateSettings)
    slo: SloSettings = Field(default_factory=SloSettings)


class OcrSettings(BaseModel):
    """Baidu Unlimited-OCR / vLLM multimodal document transcription settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    endpoint_url: str = Field(
        default="https://qianfan.baidubce.com/v2/chat/completions",
        min_length=1,
    )
    model: str = Field(default="unlimited-ocr-2", min_length=1)
    api_key: str | None = None
    timeout_seconds: float = Field(default=90.0, gt=0.0, le=600.0)
    max_output_tokens: int = Field(default=8192, ge=256, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_pages_per_batch: int = Field(default=8, ge=1, le=64)
    max_file_bytes: int = Field(default=20971520, ge=1024, le=104857600)
    pdf_render_scale: float = Field(default=2.0, ge=1.0, le=4.0)
