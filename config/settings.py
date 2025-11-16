# config/settings.py
from __future__ import annotations
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    project_id: str = Field(..., alias="PROJECT_ID")
    location: str   = Field("us-central1", alias="LOCATION")

    bucket: str         = Field("askyourdocs-bucket", alias="BUCKET")
    embedding_model: str = Field("text-embedding-004", alias="EMBEDDING_MODEL")
    index_name: str     = Field("askyourdocs", alias="INDEX_NAME")

    data_dir: Path   = Field("data", alias="DATA_DIR")
    chroma_dir: Path = Field("vectorstore", alias="CHROMA_DIR")

    # IMPORTANT: versioned Gemini ID
    chat_model: str | None = Field("gemini-2.0-flash-001", alias="CHAT_MODEL")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

settings = Settings()

