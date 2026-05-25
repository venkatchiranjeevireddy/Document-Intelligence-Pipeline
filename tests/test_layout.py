"""Unit tests for layout region classification."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.layout import LayoutClassifier
from app.schemas import OCRTextBlock, RegionType


def _make_test_page() -> tuple[np.ndarray, list[OCRTextBlock]]:
    """Create a synthetic page image and OCR blocks."""
    image = Image.new("RGB", (400, 600), color=(255, 255, 255))
    array = np.array(image)
    blocks = [
        OCRTextBlock(
            text="INVOICE HEADER",
            bbox=[50.0, 30.0, 350.0, 60.0],
            confidence=0.95,
        ),
        OCRTextBlock(
            text="Line item description for services rendered.",
            bbox=[50.0, 200.0, 350.0, 240.0],
            confidence=0.90,
        ),
        OCRTextBlock(
            text="Total: $1,234.56",
            bbox=[50.0, 520.0, 250.0, 550.0],
            confidence=0.88,
        ),
    ]
    return array, blocks


def test_layout_heuristic_classification(test_settings) -> None:
    """
    Heuristic layout mode should classify regions without HuggingFace model.

    Args:
        test_settings: Test settings with heuristic-only layout.
    """
    classifier = LayoutClassifier(test_settings)
    image, blocks = _make_test_page()
    regions = classifier.classify_page(image, blocks)

    assert len(regions) == 3
    types = {r.type for r in regions}
    assert RegionType.HEADER in types or RegionType.TITLE in types
    assert RegionType.PARAGRAPH in types
    for region in regions:
        assert len(region.bbox) == 4
        assert region.text
        assert 0.0 <= region.confidence <= 1.0


@pytest.mark.integration
@pytest.mark.slow
def test_layout_empty_blocks_returns_empty(test_settings) -> None:
    """Empty OCR input should return no layout regions."""
    classifier = LayoutClassifier(test_settings)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    regions = classifier.classify_page(image, [])
    assert regions == []
