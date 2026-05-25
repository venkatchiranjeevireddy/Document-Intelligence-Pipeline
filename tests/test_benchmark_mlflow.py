"""Unit tests for benchmark metrics and confusion matrix helpers."""

from __future__ import annotations

from experiments.benchmark import (
    PADDING_LABEL,
    build_confusion_matrix,
    compute_region_metrics,
    _align_label_sequences,
)


def test_align_label_sequences_pads_shorter_list() -> None:
    """Shorter list should be padded with Other."""
    y_true, y_pred = _align_label_sequences(["Header"], ["Header", "Footer"])
    assert len(y_true) == len(y_pred)
    assert y_true[1] == PADDING_LABEL


def test_build_confusion_matrix_counts() -> None:
    """Diagonal matches should increment correct cells."""
    labels, matrix = build_confusion_matrix(
        ["Header", "Paragraph"],
        ["Header", "Footer"],
        labels=["Header", "Paragraph", "Footer", PADDING_LABEL],
    )
    header_idx = labels.index("Header")
    footer_idx = labels.index("Footer")
    assert matrix[header_idx][header_idx] == 1
    assert matrix[0][footer_idx] == 0


def test_compute_region_metrics_returns_confusion_inputs() -> None:
    """Metrics dict should include y_true and y_pred for MLflow artifacts."""
    result = compute_region_metrics(
        ["Header", "Paragraph"],
        ["Header", "Paragraph", "Footer"],
    )
    assert "precision" in result
    assert "recall" in result
    assert "f1" in result
    assert "y_true" in result
    assert "y_pred" in result
    assert len(result["y_true"]) == len(result["y_pred"])
