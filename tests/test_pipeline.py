"""Integration tests for the full document intelligence pipeline."""

from __future__ import annotations

import pytest

from app.pipeline import DocumentIntelligencePipeline
from app.schemas import DocumentType, ParsedDocument
from app.validation import DocumentValidationError

pytest.importorskip("paddleocr", reason="PaddleOCR not installed")


@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_parse_invoice(invoice_pdf, test_settings) -> None:
    """
    Full pipeline should parse invoice PDF into structured JSON.

    Args:
        invoice_pdf: Path to invoice sample.
        test_settings: Test configuration.
    """
    pipeline = DocumentIntelligencePipeline(settings=test_settings)
    result = pipeline.parse_file(invoice_pdf, save_output=False)

    _assert_valid_result(result)


@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_parse_form(form_pdf, test_settings) -> None:
    """Full pipeline should parse W-9 form PDF."""
    pipeline = DocumentIntelligencePipeline(settings=test_settings)
    result = pipeline.parse_file(form_pdf, save_output=False)

    _assert_valid_result(result)
    assert result.document_type in (
        DocumentType.FORM,
        DocumentType.UNKNOWN,
    )


@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_parse_research_paper(research_pdf, test_settings) -> None:
    """Full pipeline should parse arXiv research paper (first pages)."""
    pipeline = DocumentIntelligencePipeline(settings=test_settings)
    result = pipeline.parse_file(research_pdf, save_output=False)

    _assert_valid_result(result)
    assert result.metadata.total_pages >= 1


def test_pipeline_rejects_non_pdf(test_settings, tmp_path) -> None:
    """Pipeline should reject non-PDF files via validation."""
    bad_file = tmp_path / "fake.pdf"
    bad_file.write_bytes(b"this is not a pdf")
    pipeline = DocumentIntelligencePipeline(settings=test_settings)

    with pytest.raises(DocumentValidationError):
        pipeline.parse_file(bad_file, save_output=False)


def _assert_valid_result(result: ParsedDocument) -> None:
    """
    Assert parsed document has expected structure.

    Args:
        result: Pipeline output.
    """
    assert isinstance(result, ParsedDocument)
    assert result.metadata.total_pages >= 1
    assert result.metadata.processing_time_ms >= 0
    assert len(result.pages) == result.metadata.total_pages

    for page in result.pages:
        assert page.page_number >= 1
        for region in page.regions:
            assert region.text is not None
            assert len(region.bbox) == 4
            assert 0.0 <= region.confidence <= 1.0
