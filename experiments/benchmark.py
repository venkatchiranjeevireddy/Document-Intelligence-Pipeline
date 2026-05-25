"""
Benchmark script: accuracy, latency, throughput across document types.

Logs one MLflow run per document with standardized metrics, tags, and
confusion-matrix artifacts. Writes summary JSON for GET /metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import mlflow

from app.config import Settings, get_settings
from app.logging_config import setup_logging
from app.pipeline import DocumentIntelligencePipeline
from app.schemas import RegionType

logger = logging.getLogger(__name__)

REGION_TYPES = [r.value for r in RegionType]
PADDING_LABEL = "Other"


def load_annotations(annotations_dir: Path, stem: str) -> Dict[str, Any]:
    """
    Load ground-truth annotation JSON for a sample document.

    Args:
        annotations_dir: Directory containing annotation files.
        stem: Filename stem (without extension).

    Returns:
        Dict[str, Any]: Annotation payload or empty dict.
    """
    path = annotations_dir / f"{stem}.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def compute_region_metrics(
    predicted_types: List[str],
    ground_truth_types: List[str],
) -> Dict[str, Any]:
    """
    Compute precision, recall, F1, and confusion matrix inputs.

    Args:
        predicted_types: Predicted region type labels.
        ground_truth_types: Ground truth region type labels.

    Returns:
        Dict[str, Any]: Metrics and aligned label lists for confusion matrix.
    """
    per_type: Dict[str, Dict[str, float]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    pred_counts = _count_labels(predicted_types)
    gt_counts = _count_labels(ground_truth_types)

    all_types: Set[str] = set(REGION_TYPES) | set(pred_counts) | set(gt_counts)

    for region_type in all_types:
        tp = min(pred_counts.get(region_type, 0), gt_counts.get(region_type, 0))
        fp = max(0, pred_counts.get(region_type, 0) - tp)
        fn = max(0, gt_counts.get(region_type, 0) - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_type[region_type] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        if region_type in REGION_TYPES:
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

    macro_precision = sum(precisions) / len(precisions) if precisions else 0.0
    macro_recall = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    y_true, y_pred = _align_label_sequences(ground_truth_types, predicted_types)

    return {
        "per_region": per_type,
        "precision": round(macro_precision, 4),
        "recall": round(macro_recall, 4),
        "f1": round(macro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def _align_label_sequences(
    ground_truth: List[str],
    predicted: List[str],
) -> Tuple[List[str], List[str]]:
    """
    Pad shorter label list so confusion matrix can be built from pairs.

    Args:
        ground_truth: Ground-truth region types.
        predicted: Predicted region types.

    Returns:
        Tuple[List[str], List[str]]: Equal-length aligned sequences.
    """
    max_len = max(len(ground_truth), len(predicted), 1)
    y_true = list(ground_truth) + [PADDING_LABEL] * (max_len - len(ground_truth))
    y_pred = list(predicted) + [PADDING_LABEL] * (max_len - len(predicted))
    return y_true, y_pred


def _count_labels(labels: List[str]) -> Dict[str, int]:
    """Count label occurrences."""
    counts: Dict[str, int] = defaultdict(int)
    for label in labels:
        counts[label] += 1
    return dict(counts)


def build_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    labels: Optional[List[str]] = None,
) -> Tuple[List[str], List[List[int]]]:
    """
    Build confusion matrix counts for region classification.

    Args:
        y_true: Ground-truth labels (aligned length).
        y_pred: Predicted labels (aligned length).
        labels: Matrix axis labels; defaults to REGION_TYPES + Other.

    Returns:
        Tuple[List[str], List[List[int]]]: Axis labels and count matrix.
    """
    if labels is None:
        labels = REGION_TYPES + [PADDING_LABEL]

    index = {label: idx for idx, label in enumerate(labels)}
    size = len(labels)
    matrix = [[0] * size for _ in range(size)]

    for true_label, pred_label in zip(y_true, y_pred):
        ti = index.get(true_label, index.get(PADDING_LABEL, size - 1))
        pi = index.get(pred_label, index.get(PADDING_LABEL, size - 1))
        matrix[ti][pi] += 1

    return labels, matrix


def save_confusion_matrix_artifacts(
    y_true: List[str],
    y_pred: List[str],
    document_type: str,
    output_dir: Path,
) -> Tuple[Path, Path]:
    """
    Save confusion matrix as JSON and PNG artifacts.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        document_type: Document category for filenames.
        output_dir: Directory to write artifacts.

    Returns:
        Tuple[Path, Path]: Paths to JSON and PNG files.
    """
    labels, matrix = build_confusion_matrix(y_true, y_pred)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"confusion_matrix_{document_type}.json"
    payload = {
        "document_type": document_type,
        "labels": labels,
        "matrix": matrix,
        "y_true": y_true,
        "y_pred": y_pred,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    png_path = output_dir / f"confusion_matrix_{document_type}.png"
    _plot_confusion_matrix(labels, matrix, document_type, png_path)

    return json_path, png_path


def _plot_confusion_matrix(
    labels: List[str],
    matrix: List[List[int]],
    document_type: str,
    png_path: Path,
) -> None:
    """
    Render confusion matrix heatmap to PNG.

    Args:
        labels: Axis labels.
        matrix: Count matrix.
        document_type: Title suffix.
        png_path: Output image path.
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib not installed; skipping confusion matrix PNG")
        return

    data = np.array(matrix)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"Region confusion matrix — {document_type}")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, int(data[i, j]), ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    logger.info("Saved confusion matrix plot: %s", png_path)


def _resolve_document_type(stem: str, annotation: Dict[str, Any], detected: str) -> str:
    """
    Resolve canonical document_type tag for MLflow filtering.

    Args:
        stem: PDF filename stem.
        annotation: Annotation JSON payload.
        detected: Pipeline-detected document type.

    Returns:
        str: Document type tag value.
    """
    if annotation.get("document_category"):
        return str(annotation["document_category"])
    if "invoice" in stem.lower():
        return "invoice"
    if "form" in stem.lower() or "w9" in stem.lower():
        return "form"
    if "research" in stem.lower() or "arxiv" in stem.lower():
        return "research_paper"
    return detected or "unknown"


def log_document_run(
    settings: Settings,
    doc_metrics: Dict[str, Any],
    model_name: str,
    artifact_dir: Path,
) -> None:
    """
    Log a single document benchmark as its own MLflow run.

    Args:
        settings: Application settings.
        doc_metrics: Per-document benchmark results.
        model_name: Layout model name logged as model_name param.
        artifact_dir: Directory for confusion matrix artifacts.
    """
    document_type = doc_metrics["document_type"]
    stem = Path(doc_metrics["document"]).stem

    with mlflow.start_run(run_name=f"{document_type}_{stem}"):
        mlflow.set_tag("document_type", document_type)
        mlflow.set_tag("benchmark", "region_classification")

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("document_type", document_type)
        mlflow.log_param("filename", doc_metrics["document"])
        mlflow.log_param("ocr_lang", settings.ocr_lang)
        mlflow.log_param("layout_device", settings.layout_device)

        mlflow.log_metric("num_pages", doc_metrics["num_pages"])
        mlflow.log_metric("precision", doc_metrics["precision"])
        mlflow.log_metric("recall", doc_metrics["recall"])
        mlflow.log_metric("f1_score", doc_metrics["f1_score"])
        mlflow.log_metric("avg_latency_ms", doc_metrics["avg_latency_ms"])
        mlflow.log_metric("throughput_docs_per_sec", doc_metrics["throughput_docs_per_sec"])
        mlflow.log_metric("regions_detected", doc_metrics["regions_detected"])
        mlflow.log_metric("avg_confidence", doc_metrics["avg_confidence"])

        json_path, png_path = save_confusion_matrix_artifacts(
            doc_metrics["y_true"],
            doc_metrics["y_pred"],
            document_type,
            artifact_dir,
        )
        mlflow.log_artifact(str(json_path), artifact_path="confusion_matrix")
        if png_path.exists():
            mlflow.log_artifact(str(png_path), artifact_path="confusion_matrix")

        logger.info(
            "MLflow run logged for %s (document_type=%s, f1=%.3f)",
            doc_metrics["document"],
            document_type,
            doc_metrics["f1_score"],
        )


def benchmark_document(
    pipeline: DocumentIntelligencePipeline,
    pdf_path: Path,
    annotations_dir: Path,
) -> Dict[str, Any]:
    """
    Benchmark a single document: latency, throughput, accuracy.

    Args:
        pipeline: Initialized pipeline.
        pdf_path: Path to sample PDF.
        annotations_dir: Ground truth annotations directory.

    Returns:
        Dict[str, Any]: Per-document benchmark metrics.
    """
    stem = pdf_path.stem

    start = time.perf_counter()
    result = pipeline.parse_file(pdf_path, save_output=False)
    elapsed_sec = time.perf_counter() - start

    total_pages = max(result.metadata.total_pages, 1)
    avg_latency_ms = (elapsed_sec * 1000.0) / total_pages

    predicted_types = [
        region.type.value
        for page in result.pages
        for region in page.regions
    ]

    annotations = load_annotations(annotations_dir, stem)
    gt_types = annotations.get("expected_region_types", REGION_TYPES[:3])
    document_type = _resolve_document_type(
        stem, annotations, result.document_type.value
    )

    metrics = compute_region_metrics(predicted_types, gt_types)

    confidences = [r.confidence for p in result.pages for r in p.regions]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return {
        "document": pdf_path.name,
        "document_type": document_type,
        "document_type_detected": result.document_type.value,
        "num_pages": total_pages,
        "regions_detected": len(predicted_types),
        "latency_ms_total": round(elapsed_sec * 1000.0, 2),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "throughput_docs_per_sec": round(1.0 / max(elapsed_sec, 1e-6), 4),
        "avg_confidence": round(avg_confidence, 4),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1"],
        "macro_f1": metrics["macro_f1"],
        "per_region_metrics": metrics["per_region"],
        "y_true": metrics["y_true"],
        "y_pred": metrics["y_pred"],
    }


def run_benchmark(
    settings: Optional[Settings] = None,
    sample_glob: str = "*.pdf",
) -> Dict[str, Any]:
    """
    Run full benchmark suite and log one MLflow run per document.

    Args:
        settings: Application settings.
        sample_glob: Glob pattern for sample PDFs.

    Returns:
        Dict[str, Any]: Aggregated benchmark summary.
    """
    settings = settings or get_settings()
    setup_logging(level=settings.log_level, log_format=settings.log_format)
    settings.ensure_directories()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    model_name = settings.layout_model_name
    pipeline = DocumentIntelligencePipeline(settings=settings)
    pipeline.warmup()

    samples = sorted(settings.samples_dir.glob(sample_glob))
    if not samples:
        raise FileNotFoundError(
            f"No sample PDFs found in {settings.samples_dir}. "
            "Run scripts/download_samples.sh first."
        )

    results: List[Dict[str, Any]] = []
    run_timestamp = datetime.now(timezone.utc).isoformat()

    with tempfile.TemporaryDirectory(prefix="bench_artifacts_") as tmp_dir:
        artifact_dir = Path(tmp_dir)

        for pdf_path in samples:
            logger.info("Benchmarking %s", pdf_path.name)
            doc_metrics = benchmark_document(
                pipeline, pdf_path, settings.annotations_dir
            )
            results.append(doc_metrics)
            log_document_run(settings, doc_metrics, model_name, artifact_dir)

    avg_latency = sum(r["avg_latency_ms"] for r in results) / len(results)
    avg_throughput = sum(r["throughput_docs_per_sec"] for r in results) / len(results)
    macro_f1 = sum(r["f1_score"] for r in results) / len(results)

    with mlflow.start_run(run_name=f"benchmark_summary_{run_timestamp}"):
        mlflow.set_tag("document_type", "all")
        mlflow.set_tag("benchmark", "summary")
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("document_type", "all")
        mlflow.log_param("documents_count", len(results))
        mlflow.log_metric("num_pages", sum(r["num_pages"] for r in results))
        mlflow.log_metric("precision", sum(r["precision"] for r in results) / len(results))
        mlflow.log_metric("recall", sum(r["recall"] for r in results) / len(results))
        mlflow.log_metric("f1_score", macro_f1)
        mlflow.log_metric("avg_latency_ms", avg_latency)
        mlflow.log_metric("throughput_docs_per_sec", avg_throughput)

    summary_path = settings.benchmark_results_path
    summary = {
        "last_benchmark_run": run_timestamp,
        "model_name": model_name,
        "documents_tested": len(results),
        "avg_latency_ms_per_page": round(avg_latency, 2),
        "throughput_docs_per_sec": round(avg_throughput, 4),
        "macro_f1": round(macro_f1, 4),
        "per_region_metrics": _aggregate_per_region(results),
        "mlflow_experiment": settings.mlflow_experiment_name,
        "details": {"documents": results},
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    logger.info("Benchmark summary written to %s", summary_path)
    return summary


def _aggregate_per_region(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Average per-region F1 across all benchmarked documents."""
    accum: Dict[str, List[float]] = defaultdict(list)
    for result in results:
        for region, vals in result.get("per_region_metrics", {}).items():
            accum[f"{region}_f1"].append(vals.get("f1", 0.0))
    return {
        region.replace("_f1", ""): {"f1": round(sum(scores) / len(scores), 4)}
        for region, scores in accum.items()
        if scores
    }


def main() -> None:
    """CLI entry point for benchmark script."""
    parser = argparse.ArgumentParser(description="Run document pipeline benchmark")
    parser.add_argument(
        "--samples-glob",
        default="*.pdf",
        help="Glob pattern for sample PDFs in data/samples/",
    )
    args = parser.parse_args()

    summary = run_benchmark(sample_glob=args.samples_glob)
    logger.info("Benchmark complete:\n%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
