#!/usr/bin/env python3
"""Pre-download PaddleOCR and LayoutLMv3 models during Docker build."""

from __future__ import annotations

import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("FLAGS_use_mkldnn", "0")


def preload_paddleocr() -> None:
    """Download PaddleOCR inference models."""
    logger.info("Preloading PaddleOCR models...")
    from paddleocr import PaddleOCR

    PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    logger.info("PaddleOCR models ready")


def preload_layout() -> None:
    """Download LayoutLMv3 model if not in heuristic-only mode."""
    if os.getenv("LAYOUT_USE_HEURISTIC_ONLY", "false").lower() == "true":
        logger.info("Skipping layout model preload (heuristic-only mode)")
        return
    model_name = os.getenv(
        "LAYOUT_MODEL_NAME", "nielsr/layoutlmv3-finetuned-funsd"
    )
    logger.info("Preloading layout model: %s", model_name)
    from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

    LayoutLMv3Processor.from_pretrained(model_name, apply_ocr=False)
    LayoutLMv3ForTokenClassification.from_pretrained(model_name)
    logger.info("Layout model ready")


def main() -> int:
    """
    Preload all models.

    Returns:
        int: Exit code.
    """
    try:
        preload_paddleocr()
        preload_layout()
        return 0
    except Exception as exc:
        logger.error("Model preload failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
