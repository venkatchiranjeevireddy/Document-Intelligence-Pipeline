"""Application configuration loaded from environment variables and .env file."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Central configuration for the document intelligence pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -------------------------------------------------------------------------
    # Paths
    # -------------------------------------------------------------------------
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent
    )
    data_dir: Optional[Path] = None
    samples_dir: Optional[Path] = None
    outputs_dir: Optional[Path] = None
    annotations_dir: Optional[Path] = None

    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------
    log_level: str = "INFO"
    log_format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

    # -------------------------------------------------------------------------
    # OCR (PaddleOCR)
    # -------------------------------------------------------------------------
    ocr_lang: str = "en"
    ocr_use_gpu: bool = False
    pdf_dpi: int = 200
    pdf_max_pages: int = 0  # 0 = process all pages; set e.g. 3 for faster dev/tests

    # -------------------------------------------------------------------------
    # Layout (LayoutLMv3)
    # -------------------------------------------------------------------------
    layout_model_name: str = "nielsr/layoutlmv3-finetuned-funsd"
    layout_model_fallback: str = "nielsr/layoutlmv3-finetuned-funsd"
    layout_device: str = "cpu"
    layout_confidence_threshold: float = 0.5
    layout_max_length: int = 512
    layout_use_heuristic_only: bool = False
    region_merge_iou_threshold: float = 0.5

    # -------------------------------------------------------------------------
    # API / Server
    # -------------------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    max_upload_size_mb: int = 10
    allowed_extensions: str = ".pdf"  # comma-separated, e.g. ".pdf"
    cors_origins: str = "*"

    # -------------------------------------------------------------------------
    # MLflow
    # -------------------------------------------------------------------------
    mlflow_tracking_uri: str = "file://./mlflow_tracking"
    mlflow_experiment_name: str = "document-intelligence"

    # -------------------------------------------------------------------------
    # Storage
    # -------------------------------------------------------------------------
    storage_backend: str = "json"  # json | postgres
    postgres_dsn: Optional[str] = None

    # -------------------------------------------------------------------------
    # Benchmark
    # -------------------------------------------------------------------------
    benchmark_results_path: Optional[Path] = None

    @property
    def allowed_extensions_set(self) -> FrozenSet[str]:
        """
        Parse comma-separated allowed_extensions into a normalized frozenset.

        Returns:
            FrozenSet[str]: Extensions with leading dots (e.g. {'.pdf'}).
        """
        parts = [p.strip().lower() for p in self.allowed_extensions.split(",") if p.strip()]
        if not parts:
            return frozenset({".pdf"})
        return frozenset(
            ext if ext.startswith(".") else f".{ext}" for ext in parts
        )

    def model_post_init(self, __context: object) -> None:
        """Resolve derived paths after model initialization."""
        if self.data_dir is None:
            self.data_dir = self.project_root / "data"
        if self.samples_dir is None:
            self.samples_dir = self.data_dir / "samples"
        if self.outputs_dir is None:
            self.outputs_dir = self.data_dir / "outputs"
        if self.annotations_dir is None:
            self.annotations_dir = self.data_dir / "annotations"
        if self.benchmark_results_path is None:
            self.benchmark_results_path = self.data_dir / "benchmark_results.json"

    @property
    def outputs_json_path(self) -> Path:
        """Path to JSONL output file for parsed documents."""
        return self.outputs_dir / "parsed_documents.jsonl"

    @property
    def max_upload_bytes(self) -> int:
        """Maximum upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required data directories if they do not exist."""
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)

        tracking_path = self.mlflow_tracking_uri.replace("file://", "")
        if tracking_path and not tracking_path.startswith("http"):
            Path(tracking_path).mkdir(parents=True, exist_ok=True)

        logger.debug(
            "Directories ensured: samples=%s outputs=%s",
            self.samples_dir,
            self.outputs_dir,
        )


@lru_cache
def get_settings() -> Settings:
    """
    Return cached settings instance.

    Returns:
        Settings: Application configuration singleton.
    """
    settings = Settings()
    settings.ensure_directories()
    return settings


def clear_settings_cache() -> None:
    """Clear cached settings (useful in tests)."""
    get_settings.cache_clear()
