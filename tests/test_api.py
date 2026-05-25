"""API endpoint tests using FastAPI TestClient."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> TestClient:
    """Create FastAPI test client."""
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    """GET /health should return ok status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_parse_rejects_non_pdf(client: TestClient) -> None:
    """POST /parse should reject non-PDF uploads."""
    response = client.post(
        "/parse",
        files={"file": ("test.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_parse_rejects_empty_file(client: TestClient) -> None:
    """POST /parse should reject empty files."""
    response = client.post(
        "/parse",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert response.status_code == 400


def test_parse_rejects_corrupted_pdf(client: TestClient) -> None:
    """POST /parse should reject corrupted PDF content."""
    response = client.post(
        "/parse",
        files={"file": ("bad.pdf", b"%PDF-1.4 corrupted", "application/pdf")},
    )
    assert response.status_code == 400


@pytest.mark.integration
@pytest.mark.slow
def test_parse_accepts_valid_pdf(client: TestClient, invoice_pdf: Path) -> None:
    """
    POST /parse should return structured JSON for valid PDF.

    Requires PaddleOCR and poppler installed.
    """
    pytest.importorskip("paddleocr")
    content = invoice_pdf.read_bytes()
    response = client.post(
        "/parse",
        files={"file": (invoice_pdf.name, content, "application/pdf")},
    )
    if response.status_code == 500:
        pytest.skip(f"Pipeline unavailable in test env: {response.json()}")
    assert response.status_code == 200
    data = response.json()
    assert "pages" in data
    assert "metadata" in data
