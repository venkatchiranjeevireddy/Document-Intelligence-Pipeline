"""Unit tests for document validation (no ML dependencies)."""

from __future__ import annotations

import pytest

from app.config import clear_settings_cache, get_settings
from app.validation import (
    DocumentValidationError,
    validate_file_size,
    validate_filename,
    validate_pdf_content,
    validate_upload,
)


@pytest.fixture(autouse=True)
def _reset_settings() -> None:
    """Clear settings cache before each test."""
    clear_settings_cache()


def test_validate_filename_accepts_pdf() -> None:
    """PDF extension should pass validation."""
    assert validate_filename("document.pdf") == ".pdf"


def test_validate_filename_rejects_non_pdf() -> None:
    """Non-PDF extensions should be rejected."""
    with pytest.raises(DocumentValidationError, match="Only PDF"):
        validate_filename("document.docx")


def test_validate_filename_rejects_missing_extension() -> None:
    """Files without extension should be rejected."""
    with pytest.raises(DocumentValidationError, match="extension"):
        validate_filename("noextension")


def test_validate_file_size_rejects_empty() -> None:
    """Empty files should be rejected."""
    with pytest.raises(DocumentValidationError, match="empty"):
        validate_file_size(b"")


def test_validate_file_size_rejects_oversized() -> None:
    """Files over max size should be rejected."""
    settings = get_settings()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    with pytest.raises(DocumentValidationError, match="exceeds"):
        validate_file_size(b"x" * (max_bytes + 1))


def test_validate_pdf_content_rejects_non_pdf() -> None:
    """Non-PDF magic bytes should be rejected."""
    with pytest.raises(DocumentValidationError, match="PDF header"):
        validate_pdf_content(b"NOT A PDF FILE")


def test_validate_upload_rejects_txt() -> None:
    """Full upload validation should reject .txt files."""
    with pytest.raises(DocumentValidationError):
        validate_upload(b"hello world", "notes.txt")


def test_validate_upload_accepts_valid_pdf(invoice_pdf) -> None:
    """Valid PDF bytes should pass all upload checks."""
    content = invoice_pdf.read_bytes()
    validate_upload(content, invoice_pdf.name)
