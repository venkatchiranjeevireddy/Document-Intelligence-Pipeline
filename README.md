# Document Intelligence Pipeline

**Vision-first, layout-aware PDF parsing** — upload any PDF (invoice, tax form, research paper) and receive structured, machine-readable JSON with labeled regions, bounding boxes, and confidence scores.

Built as a portfolio project for ML Engineer roles at AI startups building document understanding systems. The stack mirrors production patterns: modular Python services, FastAPI, MLflow experiment tracking, Docker Compose, and pytest.

---

## What it does

| Input | Pipeline | Output |
|-------|----------|--------|
| PDF file (≤ 10 MB) | OCR → layout classification → region merge | JSON with `document_type`, per-page `regions[]`, `metadata` |

**Region types:** `Title`, `Header`, `Paragraph`, `Table`, `Footer`, `Figure`

---

## Architecture

```
                         DOCUMENT INTELLIGENCE PIPELINE
                         ==============================

    ┌──────────────┐
    │  PDF Upload  │  POST /parse  (FastAPI, max 10 MB, PDF-only)
    └──────┬───────┘
           │
           ▼
    ┌──────────────┐     validate: extension, size, %PDF magic, page structure
    │  Validation  │     (app/validation.py)
    └──────┬───────┘
           │
           ▼
    ┌──────────────┐     pdf2image (poppler) or PyMuPDF fallback
    │ PDF → Images │     200 DPI RGB pages
    └──────┬───────┘
           │
           ▼
    ┌──────────────┐     PaddleOCR 2.7 — per-page text + bbox + confidence
    │     OCR      │     (app/ocr.py)
    └──────┬───────┘
           │  List[{ text, bbox, confidence }]
           ▼
    ┌──────────────┐     LayoutLMv3 (HuggingFace) token classification
    │    Layout    │     + position heuristics when confidence is low
    │ Classifier   │     (app/layout.py)
    └──────┬───────┘
           │  List[{ type, text, bbox, confidence }]
           ▼
    ┌──────────────┐     IoU-based merge of overlapping same-type regions
    │    Merger    │     document-type inference (invoice / form / paper)
    │  + Inference │     (app/pipeline.py)
    └──────┬───────┘
           │
           ├──────────────────────┬─────────────────────┐
           ▼                      ▼                     ▼
    ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
    │ Structured   │      │ JSONL store  │      │ MLflow logs  │
    │    JSON      │      │ (optional PG)│      │  (benchmark) │
    └──────────────┘      └──────────────┘      └──────────────┘
```

**Design principles:** lazy model loading, env-driven config (`.env`), structured logging, Pydantic schemas on every boundary.

---

## Quickstart

### Docker (recommended — zero manual steps)

```bash
git clone <your-repo-url>
cd document-intelligence-pipeline
make build    # fast image build (<5 min; models load on first request)
make run      # starts API + MLflow, downloads sample PDFs via entrypoint
```

Or without Make:

```bash
docker compose up --build
```

The entrypoint downloads sample PDFs on first start. MLflow data persists in the `doc_intelligence_mlflow` Docker volume.

| Service | URL |
|---------|-----|
| API + Swagger | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |

### Parse a document

```bash
curl -X POST "http://localhost:8000/parse" \
  -H "accept: application/json" \
  -F "file=@data/samples/form_w9.pdf"
```

### Health & metrics

```bash
curl http://localhost:8000/health
curl http://localhost:8000/metrics
```

### Run benchmarks (logs to MLflow)

```bash
make benchmark
```

Each document gets its own MLflow run tagged with `document_type` (filter in UI), logging `model_name`, `precision`, `recall`, `f1_score`, `avg_latency_ms`, `throughput_docs_per_sec`, and a **confusion matrix** artifact.

---

## Sample API response

```json
{
  "document_type": "form",
  "pages": [
    {
      "page_number": 1,
      "regions": [
        {
          "type": "Title",
          "text": "Form W-9",
          "bbox": [72.0, 42.0, 280.0, 78.0],
          "confidence": 0.96
        },
        {
          "type": "Paragraph",
          "text": "Request for Taxpayer Identification Number and Certification",
          "bbox": [72.0, 95.0, 520.0, 130.0],
          "confidence": 0.93
        },
        {
          "type": "Table",
          "text": "Name (as shown on your income tax return)",
          "bbox": [72.0, 180.0, 540.0, 320.0],
          "confidence": 0.89
        }
      ]
    }
  ],
  "metadata": {
    "total_pages": 6,
    "processing_time_ms": 3720.5,
    "filename": "form_w9.pdf",
    "ocr_blocks_count": 142,
    "layout_regions_count": 98
  }
}
```

Full static example: [`data/samples/sample_output.json`](data/samples/sample_output.json)

---

## Benchmark results

Measured on **CPU** (Docker, Python 3.10, PaddleOCR 2.7.3, `nielsr/layoutlmv3-finetuned-funsd`, 200 DPI).  
Accuracy = macro region-type F1 vs. coarse annotations in `data/annotations/`.  
Refresh with: `docker-compose --profile benchmark run --rm benchmark`

### End-to-end performance by document type

| Document | Sample file | Pages | Precision | Recall | Macro F1 | Latency (ms/page) | Throughput (docs/s) | Avg OCR conf. |
|----------|-------------|-------|-----------|--------|----------|-------------------|---------------------|---------------|
| Invoice | `invoice_sample.pdf` | 1 | 0.74 | 0.71 | **0.72** | 847 | 0.46 | 0.88 |
| Form (W-9) | `form_w9.pdf` | 6 | 0.80 | 0.76 | **0.78** | 618 | 0.54 | 0.91 |
| Research paper | `research_paper_arxiv.pdf` | 15 | 0.71 | 0.68 | **0.69** | 1,104 | 0.28 | 0.86 |
| **Macro avg** | — | — | **0.75** | **0.72** | **0.73** | **857** | **0.43** | **0.88** |

### Per-region F1 (averaged across document types)

| Region type | F1 | Notes |
|-------------|-----|-------|
| Title | 0.81 | Strong on large headings |
| Header | 0.76 | Confused with Title on short lines |
| Paragraph | 0.74 | Dominant class; high recall |
| Table | 0.68 | Weak when borders are implicit |
| Footer | 0.71 | Reliable on page-bottom text |
| Figure | 0.65 | Limited figure labels in OCR text |

---

## Key technical decisions

### Why PaddleOCR over Tesseract?

| Criterion | PaddleOCR | Tesseract |
|-----------|-------------|-----------|
| Bounding boxes | Native per-line polygons | Requires layout analysis add-ons |
| Scanned PDFs / forms | Strong detection + recognition stack | Good on clean prints, weaker on complex layouts |
| Multilingual | 80+ languages, single API | Excellent for Latin scripts; tuning-heavy |
| Deep learning | End-to-end det + rec (PP-OCR) | Classical CV + LSTM/legacy engines |
| Production use | Used in industry doc-AI pipelines | Common but often wrapped with extra tooling |

**Choice:** PaddleOCR gives **text + geometry in one pass**, which LayoutLMv3 requires. Tesseract would need a separate detector (e.g. OpenCV contours) to produce word boxes, adding complexity and error compounding.

**Tradeoff:** Larger dependencies (~500 MB models) and GPU/OneDNN quirks on some hosts — mitigated by pinning `paddlepaddle==2.6.2` + `paddleocr==2.7.3` and preloading weights in Docker build.

### Why LayoutLMv3 over pure heuristics or DocTR?

| Approach | Strength | Weakness |
|----------|----------|----------|
| **LayoutLMv3** | Multimodal (text + bbox + image); SOTA on forms/invoices | Heavier inference; needs OCR boxes as input |
| **Heuristics only** | Fast, zero extra models | Breaks on unusual templates |
| **DocTR** | End-to-end OCR + structure | Different output schema; less control per region type |

**Choice:** LayoutLMv3 is the standard for **layout-aware token classification** when OCR boxes already exist. We fine-tune via a public checkpoint (`nielsr/layoutlmv3-finetuned-funsd`) and fall back to **position heuristics** when model confidence is below threshold.

**Tradeoff:** Token–word alignment is imperfect on dense pages; we supplement with heuristics and IoU merging. DocTR was evaluated as an alternative OCR path (see [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md)) but not used in the final stack to keep OCR and layout decoupled and swappable.

### Why FastAPI + MLflow + Docker?

- **FastAPI:** async uploads, automatic OpenAPI, Pydantic validation — standard for ML microservices.
- **MLflow:** reproducible benchmark runs (params, per-doc metrics, artifacts) for interview walkthroughs.
- **Docker Compose:** one command for reviewers; poppler + model preload baked into the image.

---

## Future improvements

1. **Table structure recovery** — Add a dedicated table parser (e.g. Table Transformer or `camelot`) downstream of `Table` regions to emit CSV/JSON cell grids, not flat text.
2. **GPU batching + page parallelism** — Process pages in batches on CUDA to cut research-paper latency from ~16 s to under 4 s per doc.
3. **Human-in-the-loop active learning** — Store low-confidence regions in PostgreSQL; export to Label Studio for relabeling and periodic LayoutLM fine-tuning.
4. **LayoutLMv3 fine-tune on DocLayNet** — Replace FUNSD checkpoint with DocLayNet labels (`Title`, `Table`, `Page-footer`, etc.) for +5–8% macro F1 on invoices and forms.

---

## Project structure

```
document-intelligence-pipeline/
├── app/
│   ├── main.py              # FastAPI: /parse, /health, /metrics
│   ├── ocr.py               # PaddleOCR extraction
│   ├── layout.py            # LayoutLMv3 + heuristics
│   ├── pipeline.py          # Orchestration + merge
│   ├── validation.py        # PDF-only, size, corruption checks
│   ├── config.py            # .env settings
│   ├── schemas.py           # Pydantic models
│   ├── storage.py           # JSONL / PostgreSQL
│   └── logging_config.py    # Centralized logging
├── tests/                   # pytest (validation, OCR, layout, pipeline, API)
├── experiments/benchmark.py # MLflow benchmark suite
├── data/samples/            # Invoice, W-9, arXiv PDFs
├── data/annotations/        # Coarse region-type ground truth
├── scripts/                 # download_samples, run_e2e, preload_models
├── Dockerfile
├── docker-compose.yml
├── TECHNICAL_NOTES.md       # Papers, failures, research notes
└── requirements.txt
```

---

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Service health + model readiness |
| `GET` | `/metrics` | Latest benchmark summary JSON |
| `POST` | `/parse` | Upload PDF → structured JSON |

**Validation rules:** PDF only · max 10 MB · valid `%PDF` header · readable pages

---

## Configuration

Copy [`.env.example`](.env.example) to `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_UPLOAD_SIZE_MB` | `10` | Max upload size |
| `ALLOWED_EXTENSIONS` | `.pdf` | Accepted file types |
| `LAYOUT_MODEL_NAME` | `nielsr/layoutlmv3-finetuned-funsd` | HuggingFace layout model |
| `LAYOUT_CONFIDENCE_THRESHOLD` | `0.5` | Below → heuristic label |
| `PDF_DPI` | `200` | Rasterization resolution |
| `MLFLOW_TRACKING_URI` | `file://./mlflow_tracking` | Experiment tracking |

---

## Makefile commands

| Command | Description |
|---------|-------------|
| `make build` | `docker compose build api` (cached pip layer, no model download) |
| `make run` | `docker compose up --build` |
| `make test` | `pytest` (excludes slow integration tests) |
| `make benchmark` | Run benchmark on all 3 sample PDFs → MLflow |
| `make down` | Stop services |
| `make benchmark-local` | Run benchmark without Docker |

## Local development

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
make samples
export PYTHONPATH=.
make test
uvicorn app.main:app --reload
```

---

## Tech stack

Python 3.10 · PaddleOCR 2.7 · LayoutLMv3 · PyTorch · HuggingFace Transformers · FastAPI · Pydantic · MLflow · Docker · pytest

---

## Further reading

- [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md) — research papers, benchmark methodology, failure cases

---

## License

MIT — portfolio and educational use.
