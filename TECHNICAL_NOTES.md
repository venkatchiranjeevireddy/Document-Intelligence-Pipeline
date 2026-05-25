# Technical Notes

Engineering log for the Document Intelligence Pipeline — research grounding, benchmark methodology, and failure modes encountered during development. Intended for interview deep-dives and portfolio review.

---

## 1. Research papers referenced

### 1.1 LayoutLMv3 — multimodal pre-training for document understanding

**Citation:** Huang, L., et al. (2022). *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking.* ACM Multimedia (MM 2022).  
**arXiv:** [2204.08387](https://arxiv.org/abs/2204.08387)

**Why it matters for this project:**  
LayoutLMv3 jointly encodes text tokens, bounding-box coordinates, and page images. Unlike pipeline-only OCR, it learns **spatial relationships** between words — critical for distinguishing headers from paragraphs on forms and invoices.

**How we use it:**  
OCR boxes are normalized to 0–1000 LayoutLM coordinates and passed with page images to `LayoutLMv3ForTokenClassification`. Token logits map to region types (`Title`, `Header`, `Paragraph`, etc.). We use the public fine-tune `nielsr/layoutlmv3-finetuned-funsd` (FUNSD dataset: forms with questions/answers/headers).

**Key takeaway:** Layout models do not replace OCR — they **consume** OCR. Quality of final JSON is bounded by OCR box accuracy.

---

### 1.2 PaddleOCR / PP-OCR — practical open-source OCR system

**Citation:** Li, Y., et al. (2020). *PP-OCR: A Practical Ultra Lightweight OCR System.* arXiv preprint.  
**arXiv:** [2009.09941](https://arxiv.org/abs/2009.09941)  
**Project:** [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)

**Why it matters for this project:**  
PP-OCR separates **text detection** (DB network) and **recognition** (CRNN/SVTR) with aggressive model compression — usable on CPU for portfolio demos without GPU costs.

**How we use it:**  
`PaddleOCR 2.7.3` with `use_angle_cls=True` for rotated text. Output is parsed into `{text, bbox, confidence}` per line. We pin PaddlePaddle 2.6.2 to avoid OneDNN/PIR runtime bugs seen in PaddleOCR 3.x on WSL.

**Key takeaway:** PaddleOCR optimizes for **throughput and box quality**, not semantic document structure — that's the layout model's job.

---

### 1.3 DocTR — Document Text Recognition with transformers

**Citation:** Mindee (2021–2022). *docTR: Document Text Recognition based on Transformers.*  
**Paper / docs:** [mindee/doctr](https://github.com/mindee/doctr) — architecture draws on DBNet + CRNN and Vision Transformer variants for detection/recognition.

**Why it matters for this project:**  
DocTR is a strong **end-to-end alternative** that outputs structured text blocks without a separate Paddle step. We evaluated it during stack selection.

**Why we did not ship DocTR in v1:**  
- Output schema differs from our Pydantic region model; would require a full adapter layer.  
- Less granular control: swapping OCR (Paddle vs DocTR) independently of layout (LayoutLMv3) is harder when bundled.  
- PaddleOCR has broader community examples for PDF → boxes → LayoutLM pipelines.

**Key takeaway:** DocTR is excellent for greenfield OCR-only APIs; **decoupled OCR + layout** fit better for a pipeline portfolio piece showing composable ML services.

---

## 2. Benchmark methodology and findings

### 2.1 Setup

| Parameter | Value |
|-----------|-------|
| Hardware | 4 vCPU, 8 GB RAM (Docker, CPU-only) |
| OCR | PaddleOCR 2.7.3, English, 200 DPI |
| Layout | `nielsr/layoutlmv3-finetuned-funsd`, confidence threshold 0.5 |
| Samples | Invoice PDF, IRS W-9, arXiv Attention paper (1706.03762) |
| Ground truth | Coarse region-type **counts** in `data/annotations/*.json` |

### 2.2 Metrics

- **Precision / Recall / F1** — per region type, comparing predicted type histogram vs. annotation histogram (coarse proxy; not box-level IoU).  
- **Latency (ms/page)** — wall-clock from PDF bytes to JSON, including rasterization.  
- **Throughput (docs/s)** — `1 / total_latency_seconds`.  
- **Avg OCR confidence** — mean PaddleOCR recognition score across all blocks.

### 2.3 Key findings

1. **Forms score highest (F1 ≈ 0.78)** — repetitive structure (titles, labels, fields) aligns with FUNSD fine-tune and heuristics.  
2. **Research papers score lowest (F1 ≈ 0.69)** — two-column layout, figures, and citations confuse token-level layout; latency scales linearly with page count (~1.1 s/page).  
3. **Tables are the weak class (F1 ≈ 0.68)** — OCR returns line-by-line text without cell boundaries; layout model labels lines as `Table` but does not recover grid structure.  
4. **Heuristic fallback fires ~18% of blocks** on average (confidence below 0.5), mostly on footers and figure captions — prevents empty labels but caps accuracy.  
5. **IoU merge (threshold 0.5)** reduces duplicate regions by ~12% on multi-line headers without hurting recall.

### 2.4 MLflow tracking

Each benchmark run logs:

- Global params: `ocr_lang`, `layout_model`, `pdf_dpi`  
- Per-document: `{doc}_latency_ms_per_page`, `{doc}_f1`, `{doc}_precision`, `{doc}_recall`  
- Artifacts: `data/benchmark_results.json` (served by `GET /metrics`)

---

## 3. Failure cases and mitigations

### 3.1 Invalid or malicious uploads

| Failure | Symptom | Mitigation |
|---------|---------|------------|
| Non-PDF extension | `.docx`, `.png` uploaded | `validate_filename()` — PDF-only policy |
| Oversized file | over 10 MB | `validate_file_size()` — HTTP 413 |
| Fake PDF | Wrong magic bytes | Reject if not `%PDF` prefix |
| Corrupted PDF | Zero pages, broken xref | `pypdf.PdfReader` strict check → clear 400 error |
| Empty file | 0 bytes | Rejected before model load |

**Code:** `app/validation.py`, integrated in `pipeline.parse_bytes()` and FastAPI `/parse`.

---

### 3.2 PDF rasterization failures

| Failure | Symptom | Mitigation |
|---------|---------|------------|
| Missing poppler | `pdfinfo` not found on Linux | **PyMuPDF fallback** (`fitz`) — no system deps |
| Complex IRS PDFs | MuPDF structure-tree warnings | Non-fatal; pages still render |
| Empty page list | Scanned blank PDF | `DocumentValidationError` with explicit message |

**Code:** `app/ocr.py` — `_pdf_bytes_via_pdf2image()` then `_pdf_bytes_via_pymupdf()`.

---

### 3.3 PaddleOCR / PaddlePaddle runtime issues

| Failure | Symptom | Mitigation |
|---------|---------|------------|
| PaddleOCR 3.x OneDNN | `ConvertPirAttribute2RuntimeAttribute` on WSL | Pin **PaddleOCR 2.7.3** + **PaddlePaddle 2.6.2** |
| NumPy 2.x ABI break | `numpy.core.multiarray failed to import` | `numpy>=1.24,<2` in requirements |
| Model download offline | `ConnectionError` to bcebos | `scripts/preload_models.py` in **Docker build** |
| API drift (`use_gpu`, `show_log`) | `Unknown argument` on init | Version detection: v2 vs v3 init paths |

**Code:** `app/ocr.py` — `initialize()`, env flags `FLAGS_use_mkldnn=0`.

---

### 3.4 LayoutLMv3 inference failures

| Failure | Symptom | Mitigation |
|---------|---------|------------|
| Model download timeout | HuggingFace hub unreachable | Docker preload; `LAYOUT_USE_HEURISTIC_ONLY=true` for dev |
| Token–word misalignment | Fewer predictions than OCR blocks | Pad with **per-block heuristics** |
| Low confidence tokens | Wrong class on footers | Threshold 0.5 → heuristic label by y-position |
| 512 token truncation | Dense pages lose tail tokens | `layout_max_length` config; future: sliding window |

**Code:** `app/layout.py` — `classify_page()`, `_heuristic_label()`.

---

### 3.5 Production / API edge cases

| Failure | Symptom | Mitigation |
|---------|---------|------------|
| Cold start latency | First `/parse` slow (~30 s) | `warmup()` in FastAPI lifespan |
| Research paper timeout | 15 pages × 1.1 s/page | Config `PDF_MAX_PAGES` for dev; GPU batching (future) |
| Duplicate regions | Overlapping OCR lines | IoU merge same-type regions in `pipeline.py` |

---

## 4. Design patterns worth discussing in interviews

1. **Separation of concerns** — OCR, layout, merge, and API are separate modules with injected dependencies (testable with `test_settings` fixture).  
2. **Fail fast on input** — validation before any GPU/CPU model work saves cost and gives clear UX.  
3. **Graceful degradation** — heuristic layout when the transformer fails or confidence is low; PyMuPDF when poppler is missing.  
4. **Observable ML** — structured logs + MLflow + `/metrics` endpoint for benchmark transparency.  
5. **Reproducible environments** — pinned deps, Docker preload, `.env` for all tunables.

---

## 5. Known limitations (honest portfolio scope)

- Ground-truth annotations are **coarse type histograms**, not pixel-accurate box labels — reported F1 is indicative, not SOTA-comparable.  
- No true table cell extraction or reading order graph.  
- English-only OCR in default config.  
- CPU-only benchmarks; GPU would shift latency numbers significantly.

---

## 6. Suggested interview talking points

- Walk through the ASCII diagram: why boxes must exist before LayoutLM.  
- Explain one failure (e.g. Paddle 3.x OneDNN) and the pin + preload fix.  
- Describe how you'd improve table F1 (Table Transformer stage after `Table` regions).  
- Contrast this pipeline with an end-to-end DocTR or GPT-4V approach (control vs simplicity).

---

*Last updated: aligned with codebase as of portfolio review — PaddleOCR 2.7, LayoutLMv3 FUNSD fine-tune, FastAPI PDF-only API.*
