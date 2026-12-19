"""Single loader assembling configuration files with environment overrides."""

import json
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from traffic_law_qa.config.settings import AppSettings

PROMPT_NAMES: tuple[str, ...] = (
    "decomposer",
    "grader",
    "rewriter",
    "synthesizer",
    "batch_grader",
    "batch_rewriter",
)


class SettingsLoader:
    """Loads externalized TOML, JSON, prompt, environment resources into AppSettings."""

    def __init__(
        self,
        root_dir: Path | None = None,
        configs_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._root = (root_dir or Path(__file__).resolve().parents[3]).resolve()
        self._configs_dir = (configs_dir or (self._root / "configs")).resolve()
        self._env: Mapping[str, str] = os.environ if env is None else env

    def load(self) -> AppSettings:
        """Read resource files, apply environment overrides, validate via Pydantic."""
        app_raw = self._read_toml(self._configs_dir / "app.toml")
        inference_raw = self._read_toml(self._configs_dir / "inference.toml")
        embedding_raw = self._read_toml(self._configs_dir / "embedding.toml")
        retriever_raw = self._read_toml(self._configs_dir / "retriever.toml")
        lexicon_file = self._configs_dir / "legal_lexicon.toml"
        default_lexicon = self._root / "configs" / "legal_lexicon.toml"
        lexicon_raw = self._read_toml(lexicon_file if lexicon_file.is_file() else default_lexicon)
        classifier_raw = self._read_toml(self._configs_dir / "classifier.toml")
        classifier_raw["jev_api_key"] = self._env.get("TYPESAFE_API_KEY") or None
        if self._env.get("JEV_MODEL"):
            classifier_raw["jev_model"] = self._env["JEV_MODEL"]
        if self._env.get("JEV_TIMEOUT_SECONDS"):
            classifier_raw["jev_timeout_seconds"] = float(self._env["JEV_TIMEOUT_SECONDS"])
        if self._env.get("JEV_MIN_CONFIDENCE"):
            classifier_raw["jev_min_confidence"] = float(self._env["JEV_MIN_CONFIDENCE"])
        if "JEV_ESCALATION_ONLY" in self._env:
            classifier_raw["jev_escalation_only"] = self._parse_bool(
                self._env["JEV_ESCALATION_ONLY"]
            )
        ops_file = self._configs_dir / "ops.toml"
        default_ops = self._root / "configs" / "ops.toml"
        ops_raw = self._read_toml(ops_file if ops_file.is_file() else default_ops)
        ocr_file = self._configs_dir / "ocr.toml"
        default_ocr = self._root / "configs" / "ocr.toml"
        ocr_raw = dict(self._read_toml(ocr_file if ocr_file.is_file() else default_ocr))
        if self._env.get("BAIDU_OCR_ENDPOINT_URL"):
            ocr_raw["endpoint_url"] = self._env["BAIDU_OCR_ENDPOINT_URL"]
        if self._env.get("BAIDU_OCR_MODEL"):
            ocr_raw["model"] = self._env["BAIDU_OCR_MODEL"]
        if self._env.get("BAIDU_OCR_API_KEY"):
            ocr_raw["api_key"] = self._env["BAIDU_OCR_API_KEY"]
        eval_gate_raw = self._read_json(self._configs_dir / "eval_gate.json")

        paths_cfg = dict(app_raw["paths"])
        prompts_dir = self._resolve_path(paths_cfg["prompts_dir"])
        responses_raw = self._read_toml(prompts_dir / "responses.toml")
        prompts = {
            name: (prompts_dir / "agent" / f"{name}.txt").read_text(encoding="utf-8").strip()
            for name in PROMPT_NAMES
        }
        ocr_prompt_file = prompts_dir / "ocr_legal_markdown.txt"
        ocr_prompt = (
            ocr_prompt_file.read_text(encoding="utf-8").strip() if ocr_prompt_file.is_file() else ""
        )

        server = dict(app_raw["server"])
        if self._env.get("APP_ENV"):
            server["app_env"] = self._env["APP_ENV"].strip().lower()
        if "HOST" in self._env:
            server["host"] = self._env["HOST"]
        if "PORT" in self._env:
            server["port"] = int(self._env["PORT"])
        if "DEPLOYMENT_MODE" in self._env:
            server["deployment_mode"] = self._env["DEPLOYMENT_MODE"]
        if "MAX_CONCURRENT_REQUESTS" in self._env:
            server["max_concurrent_requests"] = int(self._env["MAX_CONCURRENT_REQUESTS"])
        if "EXPOSE_INTERNAL_IN_UNIFIED" in self._env:
            server["expose_internal_in_unified"] = self._parse_bool(
                self._env["EXPOSE_INTERNAL_IN_UNIFIED"]
            )

        security = dict(app_raw["security"])
        if "INTERNAL_AUTH_MODE" in self._env:
            security["internal_auth_mode"] = self._env["INTERNAL_AUTH_MODE"]
        if self._env.get("INTERNAL_SHARED_TOKEN"):
            security["internal_shared_token"] = self._env["INTERNAL_SHARED_TOKEN"]
        if self._env.get("OPS_AUTH_TOKEN"):
            security["ops_auth_token"] = self._env["OPS_AUTH_TOKEN"]
        if "TRUSTED_PROXY_HOPS" in self._env:
            security["trusted_proxy_hops"] = int(self._env["TRUSTED_PROXY_HOPS"])
        if self._env.get("GOOGLE_CLIENT_ID"):
            security["google_client_id"] = self._env["GOOGLE_CLIENT_ID"]
        if "GOOGLE_AUTH_TIMEOUT_SECONDS" in self._env:
            security["google_auth_timeout_seconds"] = float(
                self._env["GOOGLE_AUTH_TIMEOUT_SECONDS"]
            )
        if "RATE_LIMIT_ENABLED" in self._env:
            security["rate_limit_enabled"] = self._parse_bool(self._env["RATE_LIMIT_ENABLED"])

        cache = dict(app_raw["cache"])
        if "CACHE_BACKEND" in self._env:
            cache["backend"] = self._env["CACHE_BACKEND"]
        if "REDIS_URL" in self._env:
            cache["redis_url"] = self._env["REDIS_URL"]
        if "CACHE_VERSION" in self._env:
            cache["version"] = self._env["CACHE_VERSION"]
        if "CACHE_TTL_SECONDS" in self._env:
            cache["ttl_seconds"] = int(self._env["CACHE_TTL_SECONDS"])
        if "SEMANTIC_CACHE_ENABLED" in self._env:
            cache["semantic_enabled"] = self._parse_bool(self._env["SEMANTIC_CACHE_ENABLED"])
        if "SINGLEFLIGHT_ENABLED" in self._env:
            cache["singleflight_enabled"] = self._parse_bool(self._env["SINGLEFLIGHT_ENABLED"])

        database = dict(app_raw["database"])
        if "DB_BACKEND" in self._env:
            database["backend"] = self._env["DB_BACKEND"]
        sqlite_override = self._env.get("CHAT_DB_PATH")
        database["sqlite_path"] = self._resolve_path(sqlite_override or database["sqlite_path"])
        if "DATABASE_URL" in self._env:
            database["database_url"] = self._env["DATABASE_URL"]

        services = dict(app_raw["services"])
        if "EMBEDDER_URL" in self._env:
            services["embedder_url"] = self._env["EMBEDDER_URL"]
        if "RETRIEVER_URL" in self._env:
            services["retriever_url"] = self._env["RETRIEVER_URL"]
        if "AGENT_URL" in self._env:
            services["agent_url"] = self._env["AGENT_URL"]

        generation = dict(inference_raw["generation"])
        if self._env.get("LITELLM_MODEL"):
            generation["model"] = self._env["LITELLM_MODEL"]
        if self._env.get("LITELLM_MEDIUM_MODEL"):
            generation["medium_model"] = self._env["LITELLM_MEDIUM_MODEL"]
        if self._env.get("LITELLM_FALLBACK_MODEL"):
            generation["fallback_model"] = self._env["LITELLM_FALLBACK_MODEL"]
        if self._env.get("LITELLM_API_BASE"):
            generation["api_base"] = self._env["LITELLM_API_BASE"]

        reranking = dict(inference_raw["reranking"])
        if "RERANKING_ENABLED" in self._env:
            reranking["enabled"] = self._parse_bool(self._env["RERANKING_ENABLED"])
        if self._env.get("RERANKER_MODEL_NAME"):
            reranking["model"] = self._env["RERANKER_MODEL_NAME"]

        embedding = dict(embedding_raw)
        if self._env.get("EMBEDDING_PROVIDER"):
            embedding["provider"] = self._env["EMBEDDING_PROVIDER"]
        if self._env.get("EMBEDDING_MODEL_NAME"):
            embedding["model_name"] = self._env["EMBEDDING_MODEL_NAME"]

        retriever = dict(retriever_raw)
        retriever["qdrant_url"] = self._env.get("QDRANT_URL", "http://localhost:6333")
        retriever["qdrant_api_key"] = self._env.get("QDRANT_KEY") or None
        if self._env.get("QDRANT_COLLECTION"):
            retriever["collection"] = self._env["QDRANT_COLLECTION"]
        if self._env.get("SPARSE_MODEL_NAME"):
            retriever["sparse_model"] = self._env["SPARSE_MODEL_NAME"]
        if self._env.get("QDRANT_FUSION_MODE"):
            retriever["fusion_mode"] = self._env["QDRANT_FUSION_MODE"]
        if self._env.get("QDRANT_QUANTIZATION"):
            retriever["quantization"] = self._env["QDRANT_QUANTIZATION"]

        resolved_paths = {
            "web_dir": self._resolve_path(paths_cfg["web_dir"]),
            "prompts_dir": prompts_dir,
            "sql_dir": self._resolve_path(paths_cfg["sql_dir"]),
            "law_chunks_path": self._resolve_path(
                self._env.get("LAW_CHUNKS_PATH", paths_cfg["law_chunks_path"])
            ),
            "decree_chunks_path": self._resolve_path(
                self._env.get("DECREE_CHUNKS_PATH", paths_cfg["decree_chunks_path"])
            ),
            "eval_cases_path": self._resolve_path(paths_cfg["eval_cases_path"]),
        }

        return AppSettings.model_validate(
            {
                "root_dir": self._root,
                "server": server,
                "security": security,
                "cache": cache,
                "database": database,
                "services": services,
                "paths": resolved_paths,
                "inference": {
                    "generation": generation,
                    "agent": inference_raw["agent"],
                    "reranking": reranking,
                },
                "embedding": embedding,
                "retriever": retriever,
                "lexicon": lexicon_raw,
                "classifier": classifier_raw,
                "responses": responses_raw,
                "eval_gate": eval_gate_raw,
                "ops": ops_raw,
                "ocr": ocr_raw,
                "observability": {
                    "langfuse_public_key": self._env.get("LANGFUSE_PUBLIC_KEY") or None,
                    "langfuse_secret_key": self._env.get("LANGFUSE_SECRET_KEY") or None,
                    "langfuse_host": self._env.get("LANGFUSE_HOST") or None,
                },
                "ocr_prompt": ocr_prompt,
                "prompts": prompts,
            }
        )

    def _resolve_path(self, raw_path: str | Path) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else (self._root / path)

    @staticmethod
    def _read_toml(path: Path) -> dict[str, Any]:
        with path.open("rb") as handle:
            return tomllib.load(handle)

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        return dict(json.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def _parse_bool(raw: str) -> bool:
        normalized = raw.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"Invalid boolean value: {raw!r}")
