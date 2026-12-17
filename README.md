# Local RAG Hallucination Auditor

A privacy-first, local Retrieval-Augmented Generation (RAG) knowledge assistant and claim-level hallucination evaluation workbench built with **FastAPI**, **ChromaDB**, **BM25 (`rank-bm25`)**, **Ollama**, and **Pydantic**.

Unlike standard RAG demos that return unverified text and hope the prompt holds, this application pairs grounded answer generation with an automated **claim-level faithfulness auditor**, **hybrid dense + lexical retrieval**, **document lifecycle management**, a **split-pane inspection UI**, and a **golden QA benchmark suite**.

---

## Table of Contents

- [What This Project Is](#what-this-project-is)
- [Why It Exists & What Purpose It Serves](#why-it-exists--what-purpose-it-serves)
- [Why It Is Beneficial](#why-it-is-beneficial)
- [How It Works](#how-it-works)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Prerequisites & Installation](#prerequisites--installation)
- [Running the App, Tests & Benchmark](#running-the-app-tests--benchmark)
- [API Reference](#api-reference)
- [Engineering Decisions, Failure Modes & Trade-offs](#engineering-decisions-failure-modes--trade-offs)
- [Future Improvements & Roadmap](#future-improvements--roadmap)
- [License](#license)

---

## What This Project Is

**Local RAG Hallucination Auditor** is a self-hosted document question-answering and verification system that runs completely on local hardware via **Ollama**. Users upload `.pdf`, `.md`, or `.txt` files, ask questions against the indexed knowledge base, receive cited answers with clickable chunk references, and inspect a claim-by-claim audit showing which statements are **supported**, **partially supported**, or **unsupported** by the retrieved context.

---

## Why It Exists & What Purpose It Serves

Large language models can sound authoritative even when retrieving incomplete context or answering questions outside the source material. In real-world workflows—such as internal SOPs, policy manuals, technical specs, or research notes—a plausible-sounding answer without traceability is risky.

This project serves three core purposes:
1. **Grounded Knowledge Retrieval:** Surfaces answers tied to specific indexed document chunks (`[doc_id_cN]`) rather than ungrounded parametric memory.
2. **Automated Hallucination Auditing:** Breaks generated responses into individual factual claims and grades each claim against the retrieved passages to compute a **Faithfulness Score** and **Hallucination Rate**.
3. **Iterative RAG Debugging & Benchmarking:** Gives developers and evaluators a side-by-side UI and repeatable CLI benchmark script to see whether mistakes stem from chunking, retrieval ranking, generation, or judge strictness.

---

## Why It Is Beneficial

- **100% Local Execution & Data Privacy:** Documents, embeddings, vector indexes, and LLM inference stay on your machine via Ollama—no external API keys, per-token cloud costs, or third-party data uploads required.
- **Hybrid Recall on Exact & Semantic Queries:** Combines dense vector similarity (`nomic-embed-text` in ChromaDB) with lexical keyword matching (`BM25Okapi`) via **Reciprocal Rank Fusion (RRF)** so exact terms, numbers, or codes are less likely to be missed.
- **Transparent Claim-Level Verification:** Moves beyond a single vague confidence number by showing per-claim verdicts (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `UNSUPPORTED`), supporting quotes, and reasoning.
- **Measurable Iteration:** Built-in unit/API tests (`pytest`) and a golden QA benchmark (`evals/run_benchmark.py`) let you quantify faithfulness, hallucination rate, and stage-by-stage latency (`retrieval_ms`, `generation_ms`, `evaluation_ms`) before and after prompt or chunking changes.

---

## How It Works

1. **Ingest & Deterministic Hashing (`app/ingestion.py`)**
   - Extracts text from uploaded `.pdf`, `.md`, or `.txt` files and computes a SHA-256 prefix `doc_id` from raw file bytes so re-uploading the same file produces a consistent identifier.
2. **Sentence-Aware Chunking with Oversized-Segment Fallback (`app/ingestion.py`)**
   - Splits normalized text along sentence/paragraph boundaries up to `chunk_size` (default `700` chars) with sentence overlap (`120` chars), while falling back to sliding-window slices if an unpunctuated segment exceeds `chunk_size`.
3. **Hybrid Indexing & Retrieval (`app/retriever.py`)**
   - Embeds chunks using `nomic-embed-text` via Ollama and upserts them into a persistent ChromaDB collection (`cosine` space).
   - At query time, retrieves top candidates via dense vector search and scores chunks lexically with `BM25Okapi`, merging rankings using Reciprocal Rank Fusion ($\text{score} = \sum \frac{1}{k + \text{rank}}$, default $k = 60$).
4. **Grounded Answer Generation (`app/generator.py`)**
   - Formats retrieved chunks with chunk IDs and metadata, instructing the generation model (`qwen2.5:7b` at low temperature) to rely strictly on the provided context, cite chunk IDs, and explicitly flag missing information.
5. **Claim-Level Hallucination Evaluation (`app/evaluator.py`)**
   - Prompts the LLM judge with a strict JSON schema (`EvaluationReport` / `ClaimVerdict`) at `temperature=0.0` to extract claims stated in the answer, grade each claim against the retrieved context, normalize/clamp out-of-bounds scores from smaller local models if needed, and deterministically compute `faithfulness_score` and `hallucination_rate`.
6. **Interactive Inspection UI (`app/static/index.html`)**
   - Serves a dark-mode dashboard where users can ingest documents, manage/delete indexed files, run queries with configurable `top_k`, click citation chips (`[doc_id_c0]`) to highlight and scroll to the corresponding chunk, and inspect claim verdicts alongside similarity bars.

---

## Key Features

- **Multi-Format Document Ingestion:** Supports `.pdf`, `.md`, and `.txt` uploads with idempotent `upsert` indexing.
- **Document Management:** List indexed documents and chunk counts (`GET /documents`) or remove a document and its chunks (`DELETE /documents/{doc_id}`) from the API or web UI.
- **Hybrid Search + RRF:** Blends semantic embeddings and BM25 token matching with transparent `rrf_score`, `vector_rank`, and `bm25_rank` fields.
- **Claim-Level Faithfulness Audit:** Returns `faithfulness_score`, `hallucination_rate`, and per-claim `verdict`, `evidence_quote`, and `reason`.
- **Golden QA Benchmark Suite:** Runs in-scope and out-of-context trap questions and exports timestamped JSON and CSV reports under `evals/runs/`.

---

## Project Structure

```text
rag-hallucination-lab/
├── app/
│   ├── __init__.py
│   ├── config.py              # Paths, collection name, embedding & generation models
│   ├── ingestion.py           # File hashing, text extraction, sentence-aware chunker
│   ├── retriever.py           # ChromaDB persistence, BM25 + RRF hybrid search, doc CRUD
│   ├── generator.py           # Context-grounded prompting & chunk citations
│   ├── evaluator.py           # Structured Pydantic claim-level faithfulness auditor
│   ├── api.py                 # FastAPI endpoints & static UI route
│   └── static/
│       └── index.html         # Split-pane inspection & document management UI
├── evals/
│   ├── golden_qa.json         # Test suite (in-scope + out-of-context trap queries)
│   └── run_benchmark.py       # Benchmark runner logging scores & latency to JSON/CSV
├── tests/
│   ├── test_rag.py            # Unit tests for chunking, hashing, extraction & schemas
│   └── test_api.py            # FastAPI TestClient endpoint tests
├── data/
│   └── chroma_db/             # Persistent local vector store (gitignored)
├── pyproject.toml             # Pytest configuration (pythonpath & testpaths)
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Prerequisites & Installation

1. **Install Python (3.11+ / 3.12 recommended) and Ollama**
   - Install [Ollama](https://ollama.com/) and ensure the Ollama service is running.
   - Pull the embedding and chat/judge models configured in `app/config.py`:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
```

2. **Clone / Open the Repository and Create a Virtual Environment**

```bash
git clone <your-repo-url>
cd rag-hallucination-lab
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

3. **Install Python Dependencies**

```bash
pip install -r requirements.txt
```

---

## Running the App, Tests & Benchmark

### 1. Run Unit & API Tests

```powershell
python -m pytest -v
```

### 2. Start the FastAPI Server & Web UI

```powershell
python -m uvicorn app.api:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser to upload documents, view indexed files, and run audited queries.

### 3. Run the Golden QA Benchmark

With Ollama running and documents indexed, run the benchmark suite (from a second terminal while the server runs, or directly via CLI):

```powershell
python -m evals.run_benchmark
```

Reports are written to `evals/runs/benchmark_<timestamp>.json` and `evals/runs/benchmark_<timestamp>.csv`.

---

## API Reference

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web inspection UI (`app/static/index.html`). |
| `POST` | `/ingest` | Uploads a `.pdf`, `.md`, or `.txt` file (`multipart/form-data`), chunks text, embeds via Ollama, and upserts into ChromaDB. |
| `POST` | `/query` | Accepts `{"question": "...", "top_k": 4}`, retrieves chunks via hybrid RRF, generates a cited answer, and runs claim-level faithfulness evaluation. |
| `GET` | `/documents` | Lists indexed `doc_id`s, filenames, and chunk counts. |
| `DELETE` | `/documents/{doc_id}` | Deletes all chunks belonging to `doc_id` from ChromaDB. |

---

## Engineering Decisions, Failure Modes & Trade-offs

- **Deterministic Score Recomputation + Bounds Clamping (`app/evaluator.py`):** Local 7B models occasionally emit raw counts (e.g., `3`) or out-of-range numbers for `faithfulness_score` when a `0.0–1.0` ratio is requested. Clamping values before Pydantic validation prevents benchmark crashes, and deterministically recomputing scores from `claims` verdicts keeps metrics consistent.
- **Abstention & Context-Leakage Guardrails in the Judge Prompt:** Early out-of-context trap runs showed two judge pitfalls: penalizing honest *"not mentioned in context"* statements as `UNSUPPORTED`, and pulling unrelated facts from the context that were never stated in the answer. Constraining the auditor to evaluate *only* claims explicitly present in the answer—and treat accurate abstentions on absent topics as `SUPPORTED`—resolved both issues.
- **Sentence Boundaries + Character Fallback in Chunking (`app/ingestion.py`):** Splitting strictly on punctuation avoids mid-sentence cuts in prose, while `_split_long_segment` prevents giant unpunctuated blocks or synthetic strings from exceeding `chunk_size`.
- **Hybrid BM25 + Vector Search (`app/retriever.py`):** In very small collections (such as a single-chunk test document), BM25 IDF weights can yield zero score (`bm25_rank: null`), whereas multi-document corpora benefit from combining lexical exact-match signals with dense semantic retrieval via RRF.
- **Local vs. Cloud Latency Trade-off:** Running generation and claim-level evaluation locally on consumer hardware is free and private, at the cost of higher per-query latency compared to hosted APIs—making latency breakdown logging in `evals/run_benchmark.py` especially useful.

---

## Future Improvements & Roadmap

- [ ] Add a `Dockerfile` and `docker-compose.yml` with persistent volume mounts for `data/chroma_db`.
- [ ] Persist query and evaluation runs into a local SQLite history table for regression tracking across prompt/chunk experiments.
- [ ] Add a cross-encoder reranker stage after RRF candidate retrieval to improve top-`k` precision.
- [ ] Stream generated tokens to the UI (`StreamingResponse` / SSE) while computing the claim audit on completion.
- [ ] Expand `evals/golden_qa.json` with multi-document and multi-hop test cases.

---

## License

Add your preferred license here (for example, MIT License).