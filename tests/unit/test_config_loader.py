"""Unit tests for startup configuration loading with fail-fast validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from traffic_law_qa.config.loader import SettingsLoader
from traffic_law_qa.config.settings import AppSettings


def test_load_default_repository_settings() -> None:
    root = Path(__file__).resolve().parents[2]
    loader = SettingsLoader(root_dir=root, env={})
    settings = loader.load()

    assert isinstance(settings, AppSettings)
    assert settings.server.deployment_mode == "unified"
    assert settings.inference.generation.model == "gemini/gemini-2.0-flash-lite"
    assert settings.embedding.model_name == "AITeamVN/Vietnamese_Embedding"
    assert settings.retriever.collection == "traffic_law_vn"
    assert settings.cache.semantic_enabled is False
    assert settings.classifier.similarity_threshold == 0.5
    assert "luật giao thông" in settings.responses.out_of_scope_answer.lower()
    assert "sub_questions" in settings.prompts["decomposer"]


def test_environment_overrides_apply_cleanly() -> None:
    root = Path(__file__).resolve().parents[2]
    env = {
        "DEPLOYMENT_MODE": "distributed",
        "LITELLM_MODEL": "openai/gpt-4o-mini",
        "RERANKING_ENABLED": "true",
        "DB_BACKEND": "postgres",
        "DATABASE_URL": "postgresql://user:pass@db.example.com:5432/traffic",
        "QDRANT_URL": "https://qdrant.example.com",
        "QDRANT_KEY": "secret-qdrant-key",
        "QDRANT_COLLECTION": "traffic_v2",
        "CACHE_BACKEND": "memory",
        "CACHE_VERSION": "v2",
        "SEMANTIC_CACHE_ENABLED": "true",
    }
    settings = SettingsLoader(root_dir=root, env=env).load()

    assert settings.server.deployment_mode == "distributed"
    assert settings.inference.generation.model == "openai/gpt-4o-mini"
    assert settings.inference.reranking.enabled is True
    assert settings.database.backend == "postgres"
    assert settings.database.database_url == "postgresql://user:pass@db.example.com:5432/traffic"
    assert settings.retriever.qdrant_url == "https://qdrant.example.com"
    assert settings.retriever.collection == "traffic_v2"
    assert settings.cache.backend == "memory"
    assert settings.cache.version == "v2"
    assert settings.cache.semantic_enabled is True


def test_postgres_backend_without_database_url_fails_fast() -> None:
    root = Path(__file__).resolve().parents[2]
    loader = SettingsLoader(root_dir=root, env={"DB_BACKEND": "postgres", "DATABASE_URL": ""})

    with pytest.raises(ValidationError):
        loader.load()


def test_invalid_similarity_threshold_fails_fast(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    bad_configs = tmp_path / "configs"
    bad_configs.mkdir()
    for src_file in (root / "configs").glob("*.toml"):
        target = bad_configs / src_file.name
        content = src_file.read_text(encoding="utf-8")
        if src_file.name == "classifier.toml":
            content = content.replace("similarity_threshold = 0.5", "similarity_threshold = 2.5")
        target.write_text(content, encoding="utf-8")
    (bad_configs / "eval_gate.json").write_text(
        '{"minimum_cases": 10, "maximum_score_drop": 0.05}', encoding="utf-8"
    )

    loader = SettingsLoader(root_dir=root, configs_dir=bad_configs, env={})
    with pytest.raises(ValidationError):
        loader.load()
