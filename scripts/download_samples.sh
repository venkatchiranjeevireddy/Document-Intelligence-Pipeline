#!/usr/bin/env bash
# Download publicly available sample PDFs for benchmarking.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAMPLES_DIR="${SCRIPT_DIR}/../data/samples"
mkdir -p "${SAMPLES_DIR}"

echo "Downloading sample PDFs to ${SAMPLES_DIR}..."

# Invoice sample (public business invoice PDF)
curl -fsSL -o "${SAMPLES_DIR}/invoice_sample.pdf" \
  "https://www.wmaccess.com/download/sampleinvoice.pdf" \
  || curl -fsSL -o "${SAMPLES_DIR}/invoice_sample.pdf" \
  "https://pdfobject.com/pdf/sample.pdf"

# IRS W-9 form (official public form)
curl -fsSL -o "${SAMPLES_DIR}/form_w9.pdf" \
  "https://www.irs.gov/pub/irs-pdf/fw9.pdf"

# Research paper from arXiv (classic attention paper - small PDF)
curl -fsSL -L -o "${SAMPLES_DIR}/research_paper_arxiv.pdf" \
  "https://arxiv.org/pdf/1706.03762.pdf"

echo "Sample PDFs downloaded:"
ls -lh "${SAMPLES_DIR}"/*.pdf
