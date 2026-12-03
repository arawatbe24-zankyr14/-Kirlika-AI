"""Configuration settings for the Kirlika V3.2 FastAPI backend."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

API_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="KIRLIKA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Kirlika V3.2 Accompaniment API"
    app_version: str = "3.2.0"

    output_dir: Path = API_ROOT / "data" / "jobs"
    soundfont_path: Optional[Path] = None
    model_comparison_csv: Optional[Path] = None

    device: str = "auto"  # "auto", "cpu", or "cuda"
    preload_trackers: bool = True
    max_workers: int = 1
    max_upload_mb: int = 50


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
