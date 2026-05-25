"""OCR module using PaddleOCR for text and bounding box extraction."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, List, Tuple, Union

import numpy as np
from PIL import Image

from app.config import Settings, get_settings
from app.schemas import OCRTextBlock
from app.validation import DocumentValidationError

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# Speed up PaddleX model checks in Docker/CI
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
# Avoid OneDNN PIR bugs on some Linux/WSL environments
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")


class OCREngine:
    """PaddleOCR-based text extraction with bounding boxes."""

    def __init__(self, settings: Settings | None = None) -> None:
        """
        Initialize PaddleOCR engine.

        Args:
            settings: Optional configuration override.
        """
        self.settings = settings or get_settings()
        self._ocr = None
        self._api_version = "v3"

    @property
    def is_ready(self) -> bool:
        """Return True if OCR engine is initialized."""
        return self._ocr is not None

    def initialize(self) -> None:
        """
        Lazy-load PaddleOCR to reduce startup time.

        Raises:
            RuntimeError: If PaddleOCR fails to initialize.
        """
        if self._ocr is not None:
            return
        try:
            import paddleocr as paddleocr_pkg
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is not installed. Run: pip install paddleocr"
            ) from exc

        version = getattr(paddleocr_pkg, "__version__", "3.0.0")
        logger.info(
            "Initializing PaddleOCR v%s (lang=%s, gpu=%s)",
            version,
            self.settings.ocr_lang,
            self.settings.ocr_use_gpu,
        )

        if version.startswith("2."):
            legacy_kwargs: dict[str, Any] = {
                "use_angle_cls": True,
                "lang": self.settings.ocr_lang,
                "show_log": False,
            }
            if self.settings.ocr_use_gpu:
                legacy_kwargs["use_gpu"] = True
            try:
                self._ocr = PaddleOCR(**legacy_kwargs)
            except (TypeError, ValueError):
                legacy_kwargs.pop("show_log", None)
                legacy_kwargs.pop("use_gpu", None)
                self._ocr = PaddleOCR(**legacy_kwargs)
            self._api_version = "v2"
        else:
            init_kwargs = {
                "lang": self.settings.ocr_lang,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
            }
            self._ocr = PaddleOCR(**init_kwargs)
            self._api_version = "v3"

        logger.info("PaddleOCR initialized (api=%s)", self._api_version)

    def extract_from_path(
        self, file_path: PathLike
    ) -> List[Tuple[np.ndarray, List[OCRTextBlock]]]:
        """
        Extract OCR blocks from a PDF file.

        Args:
            file_path: Path to PDF file.

        Returns:
            List of (page_image, ocr_blocks) per page.

        Raises:
            FileNotFoundError: If file does not exist.
            DocumentValidationError: If file is not a valid PDF.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        suffix = path.suffix.lower()
        if suffix != ".pdf":
            raise DocumentValidationError(
                f"Unsupported file type '{suffix}'. Only PDF files are supported."
            )

        logger.info("Extracting OCR from file: %s", path.name)
        page_images = self._pdf_to_images(path)
        return self._ocr_pages(page_images, path.name)

    def extract_from_bytes(
        self, content: bytes, filename: str
    ) -> List[Tuple[np.ndarray, List[OCRTextBlock]]]:
        """
        Extract OCR blocks from validated PDF bytes.

        Args:
            content: Raw PDF file bytes (must be pre-validated).
            filename: Original filename for logging.

        Returns:
            List of (page_image, ocr_blocks) per page.

        Raises:
            DocumentValidationError: If PDF conversion fails.
        """
        logger.info("Extracting OCR from upload: %s (%d bytes)", filename, len(content))
        page_images = self._pdf_bytes_to_images(content)
        return self._ocr_pages(page_images, filename)

    def extract_from_image(self, image: np.ndarray) -> List[OCRTextBlock]:
        """
        Run PaddleOCR on a single page image.

        Args:
            image: RGB numpy array (H, W, 3).

        Returns:
            List[OCRTextBlock]: Detected text regions.
        """
        self.initialize()
        assert self._ocr is not None

        logger.debug("Running OCR on image shape=%s", getattr(image, "shape", None))

        if self._api_version == "v3":
            raw = self._ocr.predict(image)
        else:
            raw = self._ocr.ocr(image, cls=True)

        blocks = self._parse_ocr_output(raw)
        logger.debug("OCR detected %d text blocks", len(blocks))
        return blocks

    def extract_from_image_file(self, image_path: PathLike) -> List[OCRTextBlock]:
        """
        Extract OCR blocks from a standalone image file (used in tests).

        Args:
            image_path: Path to PNG/JPEG image.

        Returns:
            List[OCRTextBlock]: Detected text blocks.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        image = np.array(Image.open(path).convert("RGB"))
        return self.extract_from_image(image)

    def _parse_ocr_output(self, raw: Any) -> List[OCRTextBlock]:
        """
        Parse PaddleOCR v2 or v3 output into OCRTextBlock list.

        Args:
            raw: Raw PaddleOCR return value.

        Returns:
            List[OCRTextBlock]: Normalized detections.
        """
        blocks: List[OCRTextBlock] = []
        if not raw:
            return blocks

        # PaddleOCR 3.x: list of dict results (one per page/image)
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            for page in raw:
                texts = page.get("rec_texts") or []
                scores = page.get("rec_scores") or []
                polys = page.get("rec_polys") or page.get("dt_polys") or []
                for idx, text in enumerate(texts):
                    if not text or not str(text).strip():
                        continue
                    poly = polys[idx] if idx < len(polys) else None
                    bbox = self._polygon_to_bbox(poly)
                    if bbox is None:
                        continue
                    score = float(scores[idx]) if idx < len(scores) else 0.5
                    blocks.append(
                        OCRTextBlock(
                            text=str(text).strip(),
                            bbox=bbox,
                            confidence=float(min(max(score, 0.0), 1.0)),
                        )
                    )
            return blocks

        # PaddleOCR 2.x: [[[polygon], (text, score)], ...]
        lines = raw[0] if isinstance(raw, list) and raw and isinstance(raw[0], list) else raw
        if lines is None:
            return blocks

        for line in lines:
            if not line or len(line) < 2:
                continue
            polygon, text_info = line[0], line[1]
            if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                text, confidence = text_info[0], text_info[1]
            else:
                text, confidence = str(text_info), 0.5
            if not text or not str(text).strip():
                continue
            bbox = self._polygon_to_bbox(polygon)
            if bbox is None:
                continue
            blocks.append(
                OCRTextBlock(
                    text=str(text).strip(),
                    bbox=bbox,
                    confidence=float(min(max(confidence, 0.0), 1.0)),
                )
            )
        return blocks

    def _polygon_to_bbox(self, polygon: Any) -> List[float] | None:
        """
        Convert polygon coordinates to axis-aligned bbox.

        Args:
            polygon: List of [x, y] points or bbox-like structure.

        Returns:
            List[float] | None: [x1, y1, x2, y2] or None if invalid.
        """
        if polygon is None:
            return None
        try:
            points = np.asarray(polygon, dtype=float)
            if points.size < 4:
                return None
            if points.ndim == 1 and len(points) == 4:
                return [float(points[0]), float(points[1]), float(points[2]), float(points[3])]
            x_coords = points[:, 0] if points.ndim == 2 else [points[0], points[2]]
            y_coords = points[:, 1] if points.ndim == 2 else [points[1], points[3]]
            return [
                float(np.min(x_coords)),
                float(np.min(y_coords)),
                float(np.max(x_coords)),
                float(np.max(y_coords)),
            ]
        except Exception as exc:
            logger.debug("Could not parse polygon: %s", exc)
            return None

    def _ocr_pages(
        self,
        page_images: List[np.ndarray],
        source_name: str,
    ) -> List[Tuple[np.ndarray, List[OCRTextBlock]]]:
        """
        Run OCR on each page image.

        Args:
            page_images: List of RGB page arrays.
            source_name: Source document name for logging.

        Returns:
            List of (image, blocks) per page.
        """
        if not page_images:
            raise DocumentValidationError(
                f"PDF '{source_name}' produced no pages. The file may be corrupted."
            )

        max_pages = self.settings.pdf_max_pages
        if max_pages > 0:
            page_images = page_images[:max_pages]
            logger.info(
                "Limiting OCR to first %d page(s) of %s (pdf_max_pages)",
                max_pages,
                source_name,
            )

        results: List[Tuple[np.ndarray, List[OCRTextBlock]]] = []
        for page_idx, image in enumerate(page_images, start=1):
            blocks = self.extract_from_image(image)
            logger.info(
                "OCR page %d/%d of %s: %d blocks",
                page_idx,
                len(page_images),
                source_name,
                len(blocks),
            )
            results.append((image, blocks))
        return results

    def _pdf_to_images(self, pdf_path: Path) -> List[np.ndarray]:
        """
        Convert PDF pages to RGB numpy arrays.

        Args:
            pdf_path: Path to PDF file.

        Returns:
            List[np.ndarray]: One image per page.

        Raises:
            DocumentValidationError: If conversion fails.
        """
        content = pdf_path.read_bytes()
        return self._pdf_bytes_to_images(content)

    def _pdf_bytes_to_images(self, content: bytes) -> List[np.ndarray]:
        """
        Convert PDF bytes to page images (poppler or PyMuPDF fallback).

        Args:
            content: PDF file bytes.

        Returns:
            List[np.ndarray]: One image per page.

        Raises:
            DocumentValidationError: If conversion fails.
        """
        images = self._pdf_bytes_via_pdf2image(content)
        if images:
            return images
        logger.debug("Using PyMuPDF for PDF rasterization (poppler not required)")
        return self._pdf_bytes_via_pymupdf(content)

    def _pdf_bytes_via_pdf2image(self, content: bytes) -> List[np.ndarray]:
        """
        Convert PDF bytes using pdf2image (requires poppler-utils).

        Args:
            content: PDF bytes.

        Returns:
            List[np.ndarray]: Page images, or empty list if poppler unavailable.
        """
        try:
            from pdf2image import convert_from_bytes
            from pdf2image.exceptions import PDFInfoNotInstalledError
        except ImportError:
            logger.debug("pdf2image not installed")
            return []

        try:
            pil_pages = convert_from_bytes(content, dpi=self.settings.pdf_dpi)
            return [np.array(page.convert("RGB")) for page in pil_pages]
        except PDFInfoNotInstalledError:
            logger.debug(
                "poppler-utils not installed; PyMuPDF fallback will be used"
            )
            return []
        except Exception as exc:
            logger.warning("pdf2image conversion failed: %s", exc)
            return []

    def _pdf_bytes_via_pymupdf(self, content: bytes) -> List[np.ndarray]:
        """
        Convert PDF bytes using PyMuPDF (no system poppler required).

        Args:
            content: PDF bytes.

        Returns:
            List[np.ndarray]: Page images.

        Raises:
            DocumentValidationError: If conversion fails.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError(
                "PDF rendering requires poppler-utils (pdf2image) or pymupdf. "
                "Install: apt-get install poppler-utils OR pip install pymupdf"
            ) from exc

        try:
            doc = fitz.open(stream=content, filetype="pdf")
            zoom = self.settings.pdf_dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            images: List[np.ndarray] = []
            for page in doc:
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, 3
                )
                images.append(arr.copy())
            doc.close()
            if not images:
                raise DocumentValidationError("PDF contains no renderable pages.")
            logger.debug("PyMuPDF rendered %d page(s)", len(images))
            return images
        except DocumentValidationError:
            raise
        except Exception as exc:
            logger.error("PyMuPDF PDF conversion failed: %s", exc)
            raise DocumentValidationError(
                f"Unable to read PDF pages: {exc}"
            ) from exc
