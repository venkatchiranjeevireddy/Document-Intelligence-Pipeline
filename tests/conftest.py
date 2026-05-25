"""Shared pytest fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from app.config import Settings, clear_settings_cache, get_settings


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return project root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def samples_dir(project_root: Path) -> Path:
    """Return path to sample PDF directory."""
    return project_root / "data" / "samples"


@pytest.fixture(scope="session")
def test_settings(project_root: Path, tmp_path_factory) -> Settings:
    """
    Provide test settings with heuristic layout (fast, no HF download).

    Returns:
        Settings: Test configuration.
    """
    clear_settings_cache()
    os.environ["LAYOUT_USE_HEURISTIC_ONLY"] = "true"
    os.environ["MAX_UPLOAD_SIZE_MB"] = "10"
    os.environ["ALLOWED_EXTENSIONS"] = ".pdf"
    os.environ["LOG_LEVEL"] = "WARNING"
    clear_settings_cache()
    settings = get_settings()
    return settings


@pytest.fixture
def sample_image_path(project_root: Path, tmp_path: Path) -> Path:
    """
    Create a synthetic image with text for OCR testing.

    Args:
        project_root: Project root path.
        tmp_path: Pytest temporary directory.

    Returns:
        Path: Path to generated PNG image.
    """
    img_path = tmp_path / "test_page.png"
    image = Image.new("RGB", (640, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((40, 80), "INVOICE #1234", fill=(0, 0, 0))
    draw.text((40, 120), "Total Amount: $500.00", fill=(0, 0, 0))
    image.save(img_path)
    return img_path


@pytest.fixture
def invoice_pdf(samples_dir: Path) -> Path:
    """Return path to invoice sample PDF if available."""
    path = samples_dir / "invoice_sample.pdf"
    if not path.exists():
        pytest.skip(f"Sample PDF not found: {path}")
    return path


@pytest.fixture
def form_pdf(samples_dir: Path) -> Path:
    """Return path to W-9 form sample PDF if available."""
    path = samples_dir / "form_w9.pdf"
    if not path.exists():
        pytest.skip(f"Sample PDF not found: {path}")
    return path


@pytest.fixture
def research_pdf(samples_dir: Path) -> Path:
    """Return path to research paper sample PDF if available."""
    path = samples_dir / "research_paper_arxiv.pdf"
    if not path.exists():
        pytest.skip(f"Sample PDF not found: {path}")
    return path


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line("markers", "integration: ML integration tests")
