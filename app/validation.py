"""Input validation for uploaded and on-disk documents."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Set

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# PDF magic bytes
PDF_MAGIC = b"%PDF"

# Common non-PDF extensions we reject explicitly
REJECTED_EXTENSIONS: Set[str] = {
    ".exe",
    ".zip",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".html",
    ".htm",
    ".txt",
    ".json",
    ".xml",
}


class DocumentValidationError(ValueError):
    """Raised when document input fails validation."""


def validate_filename(filename: str, allowed_extensions: Optional[Set[str]] = None) -> str:
    """
    Validate filename has an allowed extension.

    Args:
        filename: Original upload filename.
        allowed_extensions: Set like {'.pdf'}; defaults to settings.

    Returns:
        str: Normalized lowercase extension including dot.

    Raises:
        DocumentValidationError: If filename or extension is invalid.
    """
    if not filename or not filename.strip():
        raise DocumentValidationError("Filename is required.")

    settings = get_settings()
    allowed = allowed_extensions or settings.allowed_extensions_set

    path = Path(filename.strip())
    suffix = path.suffix.lower()

    if not suffix:
        raise DocumentValidationError(
            "File must have an extension. Only PDF files are accepted."
        )

    if suffix in REJECTED_EXTENSIONS or suffix not in allowed:
        allowed_list = ", ".join(sorted(allowed))
        raise DocumentValidationError(
            f"Unsupported file type '{suffix}'. Only PDF files are accepted: {allowed_list}"
        )

    logger.debug("Filename validated: %s (%s)", filename, suffix)
    return suffix


def validate_file_size(
    content: bytes,
    max_size_mb: Optional[int] = None,
) -> None:
    """
    Reject files exceeding configured maximum size.

    Args:
        content: Raw file bytes.
        max_size_mb: Override max size in MB.

    Raises:
        DocumentValidationError: If file is empty or too large.
    """
    settings = get_settings()
    limit_mb = max_size_mb if max_size_mb is not None else settings.max_upload_size_mb
    max_bytes = limit_mb * 1024 * 1024

    if not content:
        raise DocumentValidationError("Uploaded file is empty.")

    size = len(content)
    if size > max_bytes:
        raise DocumentValidationError(
            f"File size ({size / (1024 * 1024):.2f} MB) exceeds the maximum "
            f"allowed size of {limit_mb} MB."
        )

    logger.debug("File size validated: %d bytes (limit %d MB)", size, limit_mb)


def validate_pdf_content(content: bytes) -> None:
    """
    Validate PDF magic bytes and structural integrity.

    Args:
        content: Raw PDF bytes.

    Raises:
        DocumentValidationError: If content is not a valid PDF.
    """
    if not content.startswith(PDF_MAGIC):
        raise DocumentValidationError(
            "Invalid PDF file: file does not start with PDF header (%PDF)."
        )

    try:
        import pypdf
    except ImportError:
        try:
            import PyPDF2 as pypdf  # type: ignore
        except ImportError:
            logger.warning("pypdf not installed; skipping deep PDF structure check")
            if b"%%EOF" not in content[-1024:] and b"%%EOF" not in content:
                logger.debug("PDF EOF marker not found in trailing bytes; may still be valid")
            return

    try:
        from io import BytesIO

        reader = pypdf.PdfReader(BytesIO(content), strict=False)
        if len(reader.pages) == 0:
            raise DocumentValidationError("Corrupted PDF: document contains no pages.")
        _ = reader.pages[0]
        logger.debug("PDF validated: %d page(s)", len(reader.pages))
    except DocumentValidationError:
        raise
    except Exception as exc:
        logger.warning("PDF structure validation failed: %s", exc)
        raise DocumentValidationError(
            f"Corrupted or unreadable PDF file: {exc}"
        ) from exc


def validate_upload(
    content: bytes,
    filename: str,
    settings: Optional[Settings] = None,
) -> None:
    """
    Run all upload validations: extension, size, PDF integrity.

    Args:
        content: Raw uploaded bytes.
        filename: Original filename.
        settings: Optional settings override.

    Raises:
        DocumentValidationError: If any validation step fails.
    """
    settings = settings or get_settings()
    validate_filename(filename, settings.allowed_extensions_set)
    validate_file_size(content, settings.max_upload_size_mb)
    validate_pdf_content(content)
    logger.info(
        "Upload validated: filename=%s size_bytes=%d",
        filename,
        len(content),
    )


def validate_file_path(file_path: Path, settings: Optional[Settings] = None) -> bytes:
    """
    Validate an on-disk PDF file for pipeline processing.

    Args:
        file_path: Path to PDF file.
        settings: Optional settings override.

    Returns:
        bytes: File content after validation.

    Raises:
        DocumentValidationError: If validation fails.
        FileNotFoundError: If file does not exist.
    """
    settings = settings or get_settings()
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    validate_filename(path.name, settings.allowed_extensions_set)

    content = path.read_bytes()
    validate_file_size(content, settings.max_upload_size_mb)
    validate_pdf_content(content)

    logger.info("File path validated: %s (%d bytes)", path, len(content))
    return content
