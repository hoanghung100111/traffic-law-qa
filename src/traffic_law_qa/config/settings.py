"""Pydantic schemas validating application settings at startup."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from traffic_law_qa.config.classifier_settings import ClassifierSettings


class ServerSettings(BaseModel):
    """HTTP server binding settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    deployment_mode: Literal["unified", "distributed"] = "unified"
    cors_origins: tuple[str, ...] = ()
    max_query_length: int = Field(default=2000, ge=10, le=10000)
    request_body_limit_bytes: int = Field(default=16384, ge=1024, le=1048576)


class SecuritySettings(BaseModel):
    """Authentication, service-to-service trust, rate-limiting settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    internal_auth_mode: Literal["none", "google"] = "none"
    google_client_id: str | None = None
    google_auth_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    rate_limit_enabled: bool = True
    query_rate_limit_per_minute: int = Field(default=30, ge=1, le=10000)
    chat_rate_limit_per_minute: int = Field(default=20, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)


class CacheSettings(BaseModel):
    """Exact plus guarded semantic answer cache configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    backend: Literal["redis", "memory", "disabled"] = "redis"
    redis_url: str = "redis://localhost:6379"
    version: str = Field(default="v1", min_length=1, max_length=64)
    ttl_seconds: int = Field(default=86400, ge=1)
    socket_timeout_seconds: float = Field(default=0.25, gt=0.0, le=30.0)
    semantic_enabled: bool = True
    semantic_threshold: float = Field(default=0.93, ge=0.5, le=1.0)


class DatabaseSettings(BaseModel):
    """Relational persistence configuration for chat sessions."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    backend: Literal["sqlite", "postgres"] = "sqlite"
    sqlite_path: Path
    database_url: str | None = None
    connect_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    max_sessions_page: int = Field(default=100, ge=1, le=500)
    max_messages_page: int = Field(default=100, ge=1, le=500)

    @model_validator(mode="after")
    def validate_postgres_dsn(self) -> "DatabaseSettings":
        """Require a non-empty PostgreSQL DSN when backend is postgres."""
        if self.backend == "postgres" and (not self.database_url or not self.database_url.strip()):
            raise ValueError("DATABASE_URL is required when DB_BACKEND is 'postgres'")
        return self


class ServiceEndpointsSettings(BaseModel):
    """Internal downstream service URLs for distributed deployment mode."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    embedder_url: str = Field(min_length=1)
    retriever_url: str = Field(min_length=1)
    agent_url: str = Field(min_length=1)
    embedder_timeout_seconds: float = Field(default=10.0, gt=0.0, le=120.0)
    retriever_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    agent_timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)


class ResourcePathsSettings(BaseModel):
    """Filesystem locations for externalized non-code resources."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    web_dir: Path
    prompts_dir: Path
    sql_dir: Path
    law_chunks_path: Path
    decree_chunks_path: Path
    eval_cases_path: Path


class GenerationSettings(BaseModel):
    """LiteLLM text generation parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    provider: Literal["litellm"] = "litellm"
    model: str = Field(min_length=1)
    timeout_seconds: float = Field(gt=0.0, le=300.0)
    max_output_tokens: int = Field(ge=1, le=16384)
    temperature: float = Field(ge=0.0, le=2.0)
    num_retries: int = Field(ge=0, le=5)
    seed: int = 42


class AgentWorkflowSettings(BaseModel):
    """Bounded agent reasoning loop limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    max_sub_questions: int = Field(default=4, ge=1, le=10)
    max_rewrites: int = Field(default=2, ge=0, le=5)
    top_k_per_question: int = Field(default=5, ge=1, le=20)
    deterministic_decompose: bool = True
    score_grader_threshold: float | None = Field(default=0.35, ge=0.0, le=2.0)


class RerankingSettings(BaseModel):
    """Cross-encoder reranking parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    enabled: bool = False
    model: str = Field(min_length=1)
    candidate_multiplier: int = Field(ge=1, le=10)
    max_candidates: int = Field(ge=1, le=100)


class InferenceSettings(BaseModel):
    """Combined inference, agent loop, reranking settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    generation: GenerationSettings
    agent: AgentWorkflowSettings
    reranking: RerankingSettings


class EmbeddingSettings(BaseModel):
    """Dense vector embedding configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    provider: Literal["local_torch", "fastembed", "litellm", "http"] = "local_torch"
    model_name: str = Field(min_length=1)
    model_revision: str = "main"
    max_length: int = Field(ge=16, le=8192)
    batch_size: int = Field(ge=1, le=512)
    max_texts_per_request: int = Field(default=64, ge=1, le=256)
    dimension: int = Field(default=1024, ge=1, le=8192)


class BoostingSettings(BaseModel):
    """Structural metadata scoring boost weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    enabled: bool = True
    explicit_dieu_boost: float = Field(default=0.35, ge=0.0, le=2.0)
    explicit_khoan_boost: float = Field(default=0.20, ge=0.0, le=2.0)
    vehicle_match_boost: float = Field(default=0.22, ge=0.0, le=2.0)
    vehicle_mismatch_penalty: float = Field(default=0.28, ge=0.0, le=2.0)
    fine_field_boost: float = Field(default=0.10, ge=0.0, le=2.0)
    lexical_overlap_weight: float = Field(default=0.18, ge=0.0, le=2.0)


class GraphExpansionSettings(BaseModel):
    """Cross-reference provision graph traversal parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    enabled: bool = True
    max_expanded_chunks: int = Field(default=2, ge=0, le=10)
    attach_point_deduction_clauses: bool = True
    attach_split_siblings: bool = True
    ppr_damping: float = Field(default=0.22, gt=0.0, lt=1.0)
    ppr_iterations: int = Field(default=6, ge=1, le=20)


class RerankGateSettings(BaseModel):
    """Fast-exit confidence gate skipping cross-encoder on clear winners."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    fast_exit_enabled: bool = True
    fast_exit_margin: float = Field(default=0.25, ge=0.0, le=1.0)


class RetrieverSettings(BaseModel):
    """Hybrid dense-sparse Qdrant search settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection: str = Field(min_length=1)
    sparse_model: str = Field(min_length=1)
    fusion_mode: Literal["dbsf", "rrf"] = "dbsf"
    quantization: Literal["none", "int8", "binary"] = "none"
    source_gap: float = Field(ge=0.0, le=1.0)
    default_top_k: int = Field(default=5, ge=1, le=50)
    max_top_k: int = Field(default=50, ge=1, le=100)
    prefetch_multiplier: int = Field(default=3, ge=1, le=10)
    min_specific_results: int = Field(default=2, ge=1, le=20)
    boosting: BoostingSettings = Field(default_factory=BoostingSettings)
    graph_expansion: GraphExpansionSettings = Field(default_factory=GraphExpansionSettings)
    rerank_gate: RerankGateSettings = Field(default_factory=RerankGateSettings)
    source_prototypes: dict[str, tuple[str, ...]]


class LegalLexiconSettings(BaseModel):
    """Externalized legal terminology, vehicle mappings, OCR normalizations."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    colloquial_expansions: dict[str, str]
    vehicle_keywords: dict[str, tuple[str, ...]]
    vehicle_decree_articles: dict[str, tuple[int, ...]]
    intent_keywords: dict[str, tuple[str, ...]]
    ocr_normalizations: dict[str, str] = Field(default_factory=dict)


class ResponseTemplatesSettings(BaseModel):
    """Externalized Vietnamese fallback response templates."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    out_of_scope_answer: str = Field(min_length=1)
    no_chunks_answer: str = Field(min_length=1)
    insufficient_evidence_answer: str = Field(min_length=1)
    default_session_title: str = Field(min_length=1, max_length=120)


class EvalGateSettings(BaseModel):
    """Evaluation regression gate thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    minimum_cases: int = Field(ge=1)
    maximum_score_drop: float = Field(ge=0.0, le=1.0)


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


class AppSettings(BaseModel):
    """Root immutable configuration object loaded at startup."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    root_dir: Path
    server: ServerSettings
    security: SecuritySettings
    cache: CacheSettings
    database: DatabaseSettings
    services: ServiceEndpointsSettings
    paths: ResourcePathsSettings
    inference: InferenceSettings
    embedding: EmbeddingSettings
    retriever: RetrieverSettings
    lexicon: LegalLexiconSettings
    classifier: ClassifierSettings
    responses: ResponseTemplatesSettings
    eval_gate: EvalGateSettings
    ops: OpsSettings = Field(default_factory=OpsSettings)
    ocr: OcrSettings = Field(default_factory=OcrSettings)
    ocr_prompt: str = ""
    prompts: dict[str, str]
