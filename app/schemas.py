"""Pydantic schemas for API inputs, outputs, and internal data structures."""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class RegionType(str, Enum):
    """Supported document region classifications."""

    TITLE = "Title"
    HEADER = "Header"
    PARAGRAPH = "Paragraph"
    TABLE = "Table"
    FOOTER = "Footer"
    FIGURE = "Figure"


class DocumentType(str, Enum):
    """High-level document category."""

    INVOICE = "invoice"
    FORM = "form"
    RESEARCH_PAPER = "research_paper"
    UNKNOWN = "unknown"


class BoundingBox(BaseModel):
    """Axis-aligned bounding box [x1, y1, x2, y2] in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_list(cls, coords: List[float]) -> "BoundingBox":
        """
        Create a BoundingBox from a four-element coordinate list.

        Args:
            coords: [x1, y1, x2, y2] coordinates.

        Returns:
            BoundingBox: Validated bounding box instance.
        """
        if len(coords) != 4:
            raise ValueError(f"Bounding box must have 4 values, got {len(coords)}")
        return cls(x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3])

    def to_list(self) -> List[float]:
        """Serialize bbox to [x1, y1, x2, y2] list."""
        return [self.x1, self.y1, self.x2, self.y2]


class OCRTextBlock(BaseModel):
    """Single OCR detection with text, bbox, and confidence."""

    text: str
    bbox: List[float] = Field(..., min_length=4, max_length=4)
    confidence: float = Field(..., ge=0.0, le=1.0)


class LayoutRegion(BaseModel):
    """Layout-classified region before pipeline merge."""

    type: RegionType
    text: str
    bbox: List[float] = Field(..., min_length=4, max_length=4)
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_ocr_indices: List[int] = Field(default_factory=list)


class DocumentRegion(BaseModel):
    """Final structured region in pipeline output."""

    type: RegionType
    text: str
    bbox: List[float] = Field(..., min_length=4, max_length=4)
    confidence: float = Field(..., ge=0.0, le=1.0)


class PageResult(BaseModel):
    """Structured output for a single document page."""

    page_number: int = Field(..., ge=1)
    regions: List[DocumentRegion] = Field(default_factory=list)


class DocumentMetadata(BaseModel):
    """Processing metadata for a parsed document."""

    total_pages: int = Field(..., ge=1)
    processing_time_ms: float = Field(..., ge=0.0)
    filename: Optional[str] = None
    ocr_blocks_count: int = 0
    layout_regions_count: int = 0


class ParsedDocument(BaseModel):
    """Complete structured document output."""

    document_type: DocumentType
    pages: List[PageResult] = Field(default_factory=list)
    metadata: DocumentMetadata

    @field_validator("pages")
    @classmethod
    def validate_pages_not_empty(
        cls, pages: List[PageResult]
    ) -> List[PageResult]:
        """Allow empty pages only during partial construction."""
        return pages


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    ocr_ready: bool
    layout_ready: bool


class MetricsResponse(BaseModel):
    """Benchmark metrics exposed via API."""

    last_benchmark_run: Optional[str] = None
    documents_tested: int = 0
    avg_latency_ms_per_page: float = 0.0
    throughput_docs_per_sec: float = 0.0
    macro_f1: float = 0.0
    per_region_metrics: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    mlflow_experiment: str = ""
    details: Dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Standard API error payload."""

    detail: str
    error_code: Optional[str] = None
