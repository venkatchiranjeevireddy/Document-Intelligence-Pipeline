"""FastAPI application exposing the document intelligence pipeline."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.config import get_settings
from app.logging_config import setup_logging
from app.pipeline import DocumentIntelligencePipeline
from app.schemas import ErrorResponse, HealthResponse, MetricsResponse, ParsedDocument
from app.validation import DocumentValidationError

settings = get_settings()
setup_logging(level=settings.log_level, log_format=settings.log_format)
logger = logging.getLogger(__name__)

pipeline = DocumentIntelligencePipeline(settings=settings)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan: warm up models on startup.

    Args:
        _app: FastAPI application instance.

    Yields:
        None: Control to request handlers.
    """
    logger.info("Starting Document Intelligence Pipeline v%s", __version__)
    logger.info(
        "Config: max_upload=%dMB allowed=%s layout_model=%s",
        settings.max_upload_size_mb,
        settings.allowed_extensions_set,
        settings.layout_model_name,
    )
    try:
        pipeline.warmup()
        logger.info("Models warmed up successfully")
    except Exception as exc:
        logger.warning("Warmup deferred (lazy load on first request): %s", exc)
    yield
    logger.info("Shutting down pipeline")


app = FastAPI(
    title="Document Intelligence Pipeline",
    description=(
        "Vision-first, layout-aware document parsing: PDF → structured JSON "
        "via PaddleOCR + LayoutLMv3"
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint for load balancers and Docker.

    Returns:
        HealthResponse: Service health and model readiness flags.
    """
    logger.debug("Health check requested")
    return HealthResponse(
        status="ok",
        version=__version__,
        ocr_ready=pipeline.ocr_ready,
        layout_ready=pipeline.layout_ready,
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["system"])
async def get_metrics() -> MetricsResponse:
    """
    Return latest benchmark statistics from disk.

    Returns:
        MetricsResponse: Last benchmark run metrics.
    """
    path = settings.benchmark_results_path
    if not path.exists():
        logger.info("No benchmark results file at %s", path)
        return MetricsResponse(
            last_benchmark_run=None,
            mlflow_experiment=settings.mlflow_experiment_name,
        )
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        logger.debug("Loaded benchmark metrics from %s", path)
        return MetricsResponse(**data)
    except Exception as exc:
        logger.exception("Failed to read benchmark results")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read benchmark results: {exc}",
        ) from exc


@app.post(
    "/parse",
    response_model=ParsedDocument,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    tags=["parsing"],
)
async def parse_document(
    file: UploadFile = File(..., description="PDF file to parse (max 10MB)"),
) -> ParsedDocument:
    """
    Parse an uploaded PDF into structured JSON.

    Args:
        file: Multipart PDF upload.

    Returns:
        ParsedDocument: Structured document with regions per page.

    Raises:
        HTTPException: On validation, size, or processing errors.
    """
    if not file.filename:
        logger.warning("Parse request rejected: missing filename")
        raise HTTPException(status_code=400, detail="Filename is required")

    logger.info("Parse request received: %s", file.filename)
    content = await file.read()

    try:
        result = pipeline.parse_bytes(content, file.filename, save_output=True)
        logger.info(
            "Parse successful: %s pages=%d",
            file.filename,
            result.metadata.total_pages,
        )
        return result
    except DocumentValidationError as exc:
        logger.warning("Validation failed for %s: %s", file.filename, exc)
        status = 413 if "exceeds" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("Processing failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error parsing %s", file.filename)
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {exc}",
        ) from exc


@app.exception_handler(HTTPException)
async def http_exception_handler(_request, exc: HTTPException) -> JSONResponse:
    """Format HTTP exceptions as consistent JSON error responses."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(detail=str(exc.detail)).model_dump(),
    )
