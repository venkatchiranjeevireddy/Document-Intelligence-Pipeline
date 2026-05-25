"""Layout-aware region classification using LayoutLMv3 (HuggingFace)."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from app.config import Settings, get_settings
from app.schemas import LayoutRegion, OCRTextBlock, RegionType

logger = logging.getLogger(__name__)

DOCLAYNET_TO_REGION: Dict[str, RegionType] = {
    "title": RegionType.TITLE,
    "section-header": RegionType.HEADER,
    "page-header": RegionType.HEADER,
    "header": RegionType.HEADER,
    "question": RegionType.HEADER,
    "text": RegionType.PARAGRAPH,
    "answer": RegionType.PARAGRAPH,
    "list-item": RegionType.PARAGRAPH,
    "caption": RegionType.PARAGRAPH,
    "footnote": RegionType.FOOTER,
    "page-footer": RegionType.FOOTER,
    "footer": RegionType.FOOTER,
    "table": RegionType.TABLE,
    "picture": RegionType.FIGURE,
    "figure": RegionType.FIGURE,
    "formula": RegionType.FIGURE,
}


class LayoutClassifier:
    """LayoutLMv3-based document region classifier."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        """
        Initialize layout classifier (models loaded lazily).

        Args:
            settings: Optional configuration override.
        """
        self.settings = settings or get_settings()
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._id2label: Dict[int, str] = {}
        self._device = torch.device(
            "cuda"
            if self.settings.layout_device == "cuda" and torch.cuda.is_available()
            else "cpu"
        )

    @property
    def is_ready(self) -> bool:
        """Return True if layout model is loaded."""
        return self._model is not None or self.settings.layout_use_heuristic_only

    def initialize(self) -> None:
        """
        Load LayoutLMv3 model and processor from HuggingFace.

        Raises:
            RuntimeError: If model loading fails and heuristic fallback disabled.
        """
        if self.settings.layout_use_heuristic_only:
            logger.info("Layout classifier running in heuristic-only mode")
            return

        if self._model is not None:
            return

        try:
            from transformers import (
                LayoutLMv3ForTokenClassification,
                LayoutLMv3Processor,
                LayoutLMv3Tokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for layout classification"
            ) from exc

        model_candidates = [
            self.settings.layout_model_name,
            self.settings.layout_model_fallback,
        ]

        last_error: Optional[Exception] = None
        for model_name in model_candidates:
            if not model_name:
                continue
            try:
                logger.info("Loading LayoutLMv3 model: %s", model_name)
                self._processor = LayoutLMv3Processor.from_pretrained(
                    model_name, apply_ocr=False
                )
                # Slow tokenizer required: fast RobertaTokenizer omits bbox tensors
                self._tokenizer = LayoutLMv3Tokenizer.from_pretrained(model_name)
                self._model = LayoutLMv3ForTokenClassification.from_pretrained(
                    model_name
                )
                self._model.to(self._device)
                self._model.eval()
                self._id2label = {
                    int(k): v for k, v in self._model.config.id2label.items()
                }
                logger.info(
                    "LayoutLMv3 ready on %s (labels=%d, bbox tokenizer loaded)",
                    self._device,
                    len(self._id2label),
                )
                return
            except Exception as exc:
                last_error = exc
                logger.warning("Failed to load model %s: %s", model_name, exc)

        logger.error("All layout models failed to load; using heuristics only")
        if last_error:
            raise RuntimeError(
                f"Failed to load layout models: {last_error}"
            ) from last_error

    def classify_page(
        self,
        image: np.ndarray,
        ocr_blocks: List[OCRTextBlock],
    ) -> List[LayoutRegion]:
        """
        Classify OCR regions on a single page using LayoutLMv3 or heuristics.

        Args:
            image: Page image as RGB numpy array.
            ocr_blocks: OCR detections for the page.

        Returns:
            List[LayoutRegion]: Classified layout regions.
        """
        if not ocr_blocks:
            logger.debug("No OCR blocks to classify on page")
            return []

        height = image.shape[0]
        if self.settings.layout_use_heuristic_only or self._model is None:
            self.initialize()
            if self.settings.layout_use_heuristic_only or self._model is None:
                return self._heuristic_regions(ocr_blocks, height)

        pil_image = Image.fromarray(image).convert("RGB")
        width, height = pil_image.size

        words: List[str] = []
        boxes: List[List[int]] = []

        for block in ocr_blocks:
            words.append(block.text)
            boxes.append(self._normalize_bbox(block.bbox, width, height))

        try:
            assert self._tokenizer is not None and self._processor is not None

            text_encoding = self._tokenizer(
                words,
                boxes=boxes,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.settings.layout_max_length,
            )
            image_encoding = self._processor.image_processor(
                pil_image,
                return_tensors="pt",
            )

            input_ids = text_encoding["input_ids"].to(self._device)
            attention_mask = text_encoding["attention_mask"].to(self._device)
            bbox_tensor = text_encoding["bbox"].to(self._device)
            pixel_values = image_encoding["pixel_values"].to(self._device)

            with torch.no_grad():
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    bbox=bbox_tensor,
                    pixel_values=pixel_values,
                )

            predictions = outputs.logits.argmax(-1).squeeze(0).cpu().tolist()
            if not isinstance(predictions, list):
                predictions = [predictions]

            word_labels: List[Tuple[int, RegionType, float]] = []
            special_count = 2
            word_offset = 0

            for pred_idx, pred_id in enumerate(predictions):
                if pred_idx < special_count:
                    continue
                if word_offset >= len(ocr_blocks):
                    break
                label_name = self._id2label.get(int(pred_id), "text").lower()
                region_type = self._map_label(label_name)
                confidence = self._token_confidence(outputs.logits, pred_idx, pred_id)
                word_labels.append((word_offset, region_type, confidence))
                word_offset += 1

            if len(word_labels) < len(ocr_blocks):
                logger.debug("Token alignment incomplete; supplementing with heuristics")
                word_labels = [
                    (i, self._heuristic_label(block, height), block.confidence)
                    for i, block in enumerate(ocr_blocks)
                ]

            regions = self._blocks_to_regions(ocr_blocks, word_labels)
            logger.debug("Layout classified %d regions on page", len(regions))
            return regions

        except Exception as exc:
            logger.warning("LayoutLMv3 inference failed, using heuristics: %s", exc)
            return self._heuristic_regions(ocr_blocks, height)

    def _heuristic_regions(
        self, ocr_blocks: List[OCRTextBlock], page_height: float
    ) -> List[LayoutRegion]:
        """
        Classify all blocks using position/content heuristics only.

        Args:
            ocr_blocks: OCR detections.
            page_height: Page height in pixels.

        Returns:
            List[LayoutRegion]: Heuristic layout regions.
        """
        assignments = [
            (i, self._heuristic_label(block, page_height), block.confidence)
            for i, block in enumerate(ocr_blocks)
        ]
        return self._blocks_to_regions(ocr_blocks, assignments)

    def _blocks_to_regions(
        self,
        ocr_blocks: List[OCRTextBlock],
        assignments: List[Tuple[int, RegionType, float]],
    ) -> List[LayoutRegion]:
        """
        Convert per-block labels into LayoutRegion objects.

        Args:
            ocr_blocks: OCR text blocks.
            assignments: (block_index, region_type, confidence) tuples.

        Returns:
            List[LayoutRegion]: Classified regions.
        """
        regions: List[LayoutRegion] = []
        for block_idx, region_type, confidence in assignments:
            if block_idx >= len(ocr_blocks):
                continue
            block = ocr_blocks[block_idx]
            if confidence < self.settings.layout_confidence_threshold:
                region_type = self._heuristic_label(
                    block, max(block.bbox[3] - block.bbox[1], 1.0)
                )
            regions.append(
                LayoutRegion(
                    type=region_type,
                    text=block.text,
                    bbox=block.bbox,
                    confidence=float(confidence),
                    source_ocr_indices=[block_idx],
                )
            )
        return regions

    def _normalize_bbox(
        self, bbox: List[float], width: int, height: int
    ) -> List[int]:
        """Normalize pixel bbox to LayoutLM 0-1000 coordinate space."""
        x1, y1, x2, y2 = bbox
        return [
            int(1000 * x1 / max(width, 1)),
            int(1000 * y1 / max(height, 1)),
            int(1000 * x2 / max(width, 1)),
            int(1000 * y2 / max(height, 1)),
        ]

    def _map_label(self, label_name: str) -> RegionType:
        """Map model label string to portfolio RegionType."""
        normalized = label_name.lower().replace("_", "-").strip()
        if normalized in DOCLAYNET_TO_REGION:
            return DOCLAYNET_TO_REGION[normalized]
        for key, region in DOCLAYNET_TO_REGION.items():
            if key in normalized:
                return region
        return RegionType.PARAGRAPH

    def _heuristic_label(self, block: OCRTextBlock, page_height: float) -> RegionType:
        """Position and content heuristics when model confidence is low."""
        y_center = (block.bbox[1] + block.bbox[3]) / 2.0
        text_lower = block.text.lower()
        if y_center < page_height * 0.12:
            if len(block.text) < 80:
                return RegionType.HEADER
            return RegionType.TITLE
        if y_center > page_height * 0.88:
            return RegionType.FOOTER
        if any(k in text_lower for k in ("total", "amount", "invoice", "$", "qty")):
            if "|" in block.text or "\t" in block.text:
                return RegionType.TABLE
        if len(block.text.split()) <= 8 and block.text.isupper():
            return RegionType.HEADER
        return RegionType.PARAGRAPH

    def _token_confidence(
        self, logits: torch.Tensor, token_idx: int, pred_id: int
    ) -> float:
        """Compute softmax confidence for a token prediction."""
        if token_idx >= logits.shape[1]:
            return 0.5
        probs = torch.softmax(logits[0, token_idx], dim=-1)
        return float(probs[int(pred_id)].item())
