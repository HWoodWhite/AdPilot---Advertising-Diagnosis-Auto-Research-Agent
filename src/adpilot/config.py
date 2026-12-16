"""Configuration management for AdPilot."""

from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(
        default="https://api.deepseek.com/v1", alias="LLM_BASE_URL"
    )
    llm_model: str = Field(default="deepseek-chat", alias="LLM_MODEL")
    llm_timeout_seconds: float = Field(default=30.0, alias="LLM_TIMEOUT_SECONDS")

    embedding_api_key: str = Field(default="", alias="EMBEDDING_API_KEY")
    embedding_base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    embedding_model: str = Field(default="text-embedding-v4", alias="EMBEDDING_MODEL")

    adp_api_url: str = Field(default="http://127.0.0.1:8000", alias="ADP_API_URL")

    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com", alias="LANGFUSE_HOST"
    )
    enable_local_trace_log: bool = Field(default=True, alias="ENABLE_LOCAL_TRACE_LOG")
    trace_log_path: Path = Field(
        default=PROJECT_ROOT / "traces" / "adpilot_traces.jsonl",
        alias="TRACE_LOG_PATH",
    )

    enable_live_arxiv: bool = Field(default=False, alias="ENABLE_LIVE_ARXIV")
    literature_catalog_path: Path = Field(
        default=PROJECT_ROOT / "knowledge_base" / "literature_catalog.json"
    )

    default_data_path: Path = Field(
        default=PROJECT_ROOT / "data" / "sample_ad_performance.csv"
    )
    edge_data_path: Path = Field(
        default=PROJECT_ROOT / "data" / "edge_cases_ad_data.csv"
    )
    knowledge_base_dir: Path = Field(default=PROJECT_ROOT / "knowledge_base")

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key and self.llm_api_key.strip())

    @property
    def has_embedding_key(self) -> bool:
        return bool(self.embedding_api_key and self.embedding_api_key.strip())

    @property
    def has_langfuse_keys(self) -> bool:
        return bool(
            self.langfuse_public_key
            and self.langfuse_public_key.strip()
            and self.langfuse_secret_key
            and self.langfuse_secret_key.strip()
        )


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment."""
    return Settings()
