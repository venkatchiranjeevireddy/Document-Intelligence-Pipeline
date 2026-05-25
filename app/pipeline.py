"""End-to-end document intelligence pipeline orchestration."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

from app.config import Settings, get_settings
from app.layout import LayoutClassifier
from app.ocr import OCREngine
from app.schemas import (
    DocumentMetadata,
    DocumentRegion,
    DocumentType,
    LayoutRegion,
    PageResult,
    ParsedDocument,
)
from app.storage import DocumentStorage
from app.validation import (
    DocumentValidationError,
    validate_file_path,
    validate_upload,
)

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

INVOICE_KEYWORDS = ("invoice", "bill to", "amount due", "subtotal", "tax", "remit")
FORM_KEYWORDS = ("form", "w-9", "taxpayer", "certification", "employer identification")
RESEARCH_KEYWORDS = ("abstract", "arxiv", "references", "doi", "introduction", "figure")


class DocumentIntelligencePipeline:
    """Orchestrates OCR, layout classification, merging, and output structuring."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        ocr_engine: Optional[OCREngine] = None,
        layout_classifier: Optional[LayoutClassifier] = None,
        storage: Optional[DocumentStorage] = None,
    ) -> None:
        """
        Initialize pipeline with injectable components (for testing).

        Args:
            settings: Application settings.
            ocr_engine: OCR engine instance.
            layout_classifier: Layout classifier instance.
            storage: Document storage backend.
        """
        self.settings = settings or get_settings()
        self.ocr = ocr_engine or OCREngine(self.settings)
        self.layout = layout_classifier or LayoutClassifier(self.settings)
        self.storage = storage or DocumentStorage(self.settings)

    def parse_file(
        self,
        file_path: PathLike,
        save_output: bool = True,
    ) -> ParsedDocument:
        """
        Parse a document from disk through the full pipeline.

        Args:
            file_path: Path to PDF file.
            save_output: Whether to persist result to storage.

        Returns:
            ParsedDocument: Structured JSON-ready document.

        Raises:
            DocumentValidationError: If file fails validation.
        """
        path = Path(file_path)
        logger.info("Starting pipeline for file: %s", path)
        validate_file_path(path, self.settings)
        page_data = self.ocr.extract_from_path(path)
        return self._run_pipeline(
            page_data=page_data,
            filename=path.name,
            save_output=save_output,
        )

    def parse_bytes(
        self,
        content: bytes,
        filename: str,
        save_output: bool = True,
    ) -> ParsedDocument:
        """
        Parse uploaded document bytes after validation.

        Args:
            content: Raw file bytes.
            filename: Original filename.
            save_output: Whether to persist result.

        Returns:
            ParsedDocument: Structured document output.

        Raises:
            DocumentValidationError: If upload fails validation.
        """
        logger.info("Starting pipeline for upload: %s", filename)
        validate_upload(content, filename, self.settings)
        page_data = self.ocr.extract_from_bytes(content, filename)
        return self._run_pipeline(
            page_data=page_data,
            filename=filename,
            save_output=save_output,
        )

    def _run_pipeline(
        self,
        page_data: List[Tuple],
        filename: str,
        save_output: bool,
    ) -> ParsedDocument:
        """
        Execute OCR + layout + merge for all pages.

        Args:
            page_data: List of (image, ocr_blocks) per page.
            filename: Source filename for metadata.
            save_output: Persist to storage if True.

        Returns:
            ParsedDocument: Final structured output.
        """
        start = time.perf_counter()
        pages: List[PageResult] = []
        total_ocr = 0
        total_layout = 0
        all_text: List[str] = []

        logger.info("Processing %d page(s) for %s", len(page_data), filename)

        for page_num, (image, ocr_blocks) in enumerate(page_data, start=1):
            total_ocr += len(ocr_blocks)
            layout_regions = self.layout.classify_page(image, ocr_blocks)
            total_layout += len(layout_regions)
            merged = merge_overlapping_regions(
                layout_regions,
                iou_threshold=self.settings.region_merge_iou_threshold,
            )
            all_text.extend(r.text for r in merged)

            pages.append(
                PageResult(
                    page_number=page_num,
                    regions=[
                        DocumentRegion(
                            type=r.type,
                            text=r.text,
                            bbox=r.bbox,
                            confidence=r.confidence,
                        )
                        for r in merged
                    ],
                )
            )
            logger.debug(
                "Page %d: ocr_blocks=%d layout_regions=%d merged=%d",
                page_num,
                len(ocr_blocks),
                len(layout_regions),
                len(merged),
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        doc_type = infer_document_type(all_text, filename)

        result = ParsedDocument(
            document_type=doc_type,
            pages=pages,
            metadata=DocumentMetadata(
                total_pages=len(pages),
                processing_time_ms=round(elapsed_ms, 2),
                filename=filename,
                ocr_blocks_count=total_ocr,
                layout_regions_count=total_layout,
            ),
        )

        if save_output:
            record_id = self.storage.save(result)
            logger.info("Saved parse result with id=%s", record_id)

        logger.info(
            "Parsed %s: type=%s pages=%d regions=%d time_ms=%.0f",
            filename,
            doc_type.value,
            len(pages),
            sum(len(p.regions) for p in pages),
            elapsed_ms,
        )
        return result

    @property
    def ocr_ready(self) -> bool:
        """Check OCR engine readiness."""
        return self.ocr.is_ready

    @property
    def layout_ready(self) -> bool:
        """Check layout model readiness."""
        return self.layout.is_ready

    def warmup(self) -> None:
        """Pre-load OCR and layout models for faster first request."""
        logger.info("Warming up pipeline models")
        self.ocr.initialize()
        self.layout.initialize()
        logger.info("Pipeline warmup complete")


def bbox_iou(a: List[float], b: List[float]) -> float:
    """Compute intersection-over-union for two axis-aligned boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def merge_overlapping_regions(
    regions: List[LayoutRegion],
    iou_threshold: float = 0.5,
) -> List[LayoutRegion]:
    """Merge overlapping layout regions of the same type intelligently."""
    if not regions:
        return []

    sorted_regions = sorted(
        regions,
        key=lambda r: (r.type.value, r.bbox[1], r.bbox[0]),
    )
    merged: List[LayoutRegion] = []

    for region in sorted_regions:
        absorbed = False
        for idx, existing in enumerate(merged):
            if region.type != existing.type:
                continue
            if bbox_iou(region.bbox, existing.bbox) >= iou_threshold:
                merged[idx] = _merge_two_regions(existing, region)
                absorbed = True
                break
        if not absorbed:
            merged.append(region)

    return merged


def _merge_two_regions(a: LayoutRegion, b: LayoutRegion) -> LayoutRegion:
    """Merge two regions by union bbox, concatenated text, and max confidence."""
    bbox = [
        min(a.bbox[0], b.bbox[0]),
        min(a.bbox[1], b.bbox[1]),
        max(a.bbox[2], b.bbox[2]),
        max(a.bbox[3], b.bbox[3]),
    ]
    text_a = a.text.strip()
    text_b = b.text.strip()
    combined_text = f"{text_a} {text_b}".strip() if text_b and text_b not in text_a else (text_a or text_b)

    return LayoutRegion(
        type=a.type,
        text=combined_text,
        bbox=bbox,
        confidence=max(a.confidence, b.confidence),
        source_ocr_indices=list(set(a.source_ocr_indices + b.source_ocr_indices)),
    )


def infer_document_type(text_chunks: List[str], filename: str) -> DocumentType:
    """Infer high-level document type from text content and filename."""
    corpus = " ".join(text_chunks).lower()
    name = filename.lower()

    def score(keywords: Tuple[str, ...]) -> int:
        return sum(1 for kw in keywords if kw in corpus or kw in name)

    scores = {
        DocumentType.INVOICE: score(INVOICE_KEYWORDS),
        DocumentType.FORM: score(FORM_KEYWORDS),
        DocumentType.RESEARCH_PAPER: score(RESEARCH_KEYWORDS),
    }
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        if re.search(r"w-?9", name):
            return DocumentType.FORM
        if "invoice" in name:
            return DocumentType.INVOICE
        if "arxiv" in name or "paper" in name:
            return DocumentType.RESEARCH_PAPER
        return DocumentType.UNKNOWN
    return best
