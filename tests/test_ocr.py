"""Unit tests for PaddleOCR extraction."""

from __future__ import annotations

import pytest

from app.ocr import OCREngine
from app.schemas import OCRTextBlock


pytest.importorskip("paddleocr", reason="PaddleOCR not installed")


@pytest.mark.integration
def test_ocr_extract_from_image(sample_image_path, test_settings) -> None:
    """
    OCR should detect text on a synthetic image.

    Args:
        sample_image_path: Path to test PNG.
        test_settings: Test configuration.
    """
    engine = OCREngine(test_settings)
    blocks = engine.extract_from_image_file(sample_image_path)

    assert isinstance(blocks, list)
    assert len(blocks) >= 1
    for block in blocks:
        assert isinstance(block, OCRTextBlock)
        assert len(block.bbox) == 4
        assert 0.0 <= block.confidence <= 1.0
        assert block.text.strip()


@pytest.mark.integration
@pytest.mark.slow
def test_ocr_extract_from_pdf_first_page(invoice_pdf, test_settings) -> None:
    """
    OCR should extract blocks from the first page of a sample PDF.

    Args:
        invoice_pdf: Path to invoice PDF.
        test_settings: Test configuration.
    """
    engine = OCREngine(test_settings)
    pages = engine.extract_from_path(invoice_pdf)

    assert len(pages) >= 1
    image, blocks = pages[0]
    assert image is not None
    assert isinstance(blocks, list)
