#!/usr/bin/env python3
"""Run end-to-end pipeline on all sample PDFs (used by Docker init and CI)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.logging_config import setup_logging
from app.pipeline import DocumentIntelligencePipeline

logger = logging.getLogger(__name__)


def main() -> int:
    """
    Run pipeline on every PDF in data/samples/.

    Returns:
        int: Exit code 0 on success, 1 on any failure.
    """
    settings = get_settings()
    setup_logging(level=settings.log_level)
    samples = sorted(settings.samples_dir.glob("*.pdf"))

    if not samples:
        logger.error("No sample PDFs in %s", settings.samples_dir)
        return 1

    pipeline = DocumentIntelligencePipeline(settings=settings)
    logger.info("Warming up models before e2e run")
    pipeline.warmup()

    failures = 0
    for pdf_path in samples:
        logger.info("=" * 60)
        logger.info("Processing: %s", pdf_path.name)
        try:
            result = pipeline.parse_file(pdf_path, save_output=False)
            logger.info(
                "SUCCESS %s: type=%s pages=%d regions=%d ms=%.0f",
                pdf_path.name,
                result.document_type.value,
                result.metadata.total_pages,
                sum(len(p.regions) for p in result.pages),
                result.metadata.processing_time_ms,
            )
        except Exception as exc:
            logger.exception("FAILED %s: %s", pdf_path.name, exc)
            failures += 1

    if failures:
        logger.error("E2E run completed with %d failure(s)", failures)
        return 1

    logger.info("E2E run completed successfully for %d document(s)", len(samples))
    return 0


if __name__ == "__main__":
    sys.exit(main())
