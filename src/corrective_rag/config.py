"""Application settings, read from `CRAG_*` environment variables or `.env`."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CRAG_", env_file=".env", extra="ignore")

    mode: Literal["mock", "live"] = "mock"
    llm_provider: Literal["openai", "google_genai"] = "openai"
    llm_model: str = "gpt-5-mini"

    qdrant_path: str = "./.qdrant"
    qdrant_url: str | None = None
    collection: str = "corpus"
    data_dir: str = "data"

    top_k: int = Field(default=5, ge=1)
    max_rewrites: int = Field(default=2, ge=0)
    max_regenerations: int = Field(default=1, ge=0)
    min_coverage: float = Field(default=1.0, ge=0.0, le=1.0)
    recursion_limit: int = Field(default=25, ge=1)
