# rag-evals

A local, zero-paid-API Retrieval-Augmented Generation (RAG) pipeline in Python with retrieval evaluations (`recall@k`, `MRR`) and OpenTelemetry tracing.

Built as a focused engineering project to understand every layer of a RAG system from scratch—document loading, chunking, embeddings, vector search, grounded generation with citations, retrieval evaluation, and span-level observability—without hiding the pipeline behind a heavy orchestration framework.

## Problem

A RAG pipeline can fail in two completely different places:

1. **Retrieval failure** — the vector search fails to surface the right context chunks.
2. **Generation failure** — the right chunks are retrieved, yet the LLM hallucinates or refuses to answer.

Without measurable retrieval metrics and per-stage tracing, tuning chunk sizes or prompts is guesswork. This project pairs a minimal local RAG pipeline over the Model Context Protocol (MCP) specification docs (`tools.md`, `resources.md`, `prompts.md`) with a 20-question retrieval eval set and OpenTelemetry spans.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        A[data/*.md] --> B[load.py]
        B --> C[chunk.py]
        C --> D[embed.py<br/>all-MiniLM-L6-v2]
        D --> E[store.py<br/>ChromaDB]
    end

    subgraph Query & Tracing
        Q[Question] --> R[retrieve.py<br/>top-k search]
        E --> R
        R --> G[generate.py<br/>Ollama llama3.2:3b]
        G --> O[Answer + Citations]
        T[telemetry.py<br/>OpenTelemetry spans] -.-> R
        T -.-> G
    end

    subgraph Evaluation
        EV[eval/questions.json<br/>20 questions] --> R
        R --> M[eval.py<br/>recall@k & MRR]
    end
```

### Stack

- **Python 3.13+** managed with **uv**
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dimensional vectors)
- **Vector store:** `chromadb` (local persistent collections)
- **LLM:** `ollama` (`llama3.2:3b`, running locally at `http://localhost:11434`)
- **Observability:** `opentelemetry-sdk` (`rag.ask` parent span with `rag.retrieve` and `rag.generate` child spans exported to console)
- **Testing:** `pytest`

## How to Run

### Prerequisites

- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally with `llama3.2:3b` pulled:

```bash
ollama pull llama3.2:3b
```

### Run the pipeline, eval comparison, and traced question

```bash
uv sync
uv run rag-evals
```

This indexes the local corpus under two chunking configurations (`chunks_500` and `chunks_1200`), prints `recall@3` and `MRR` for both, and runs one traced question through `rag.ask` -> `rag.retrieve` -> `rag.generate` with console JSON spans and source citations.

### Run unit tests

```bash
uv run pytest
```

## Retrieval Evaluation Results

Evaluated on 20 questions (`eval/questions.json`: 7 `tools.md`, 7 `resources.md`, 6 `prompts.md`) using `all-MiniLM-L6-v2`, isolated Chroma collections per chunk size, and `k=3`:

| `chunk_size` | `overlap` | Chunks | `recall@3` | `MRR` |
| --- | --- | --- | --- | --- |
| 500 | 100 | 125 | 1.00 | 1.00 |
| 1200 | 200 | 51 | 1.00 | 0.97 |

See [`docs/eval-comparison.md`](docs/eval-comparison.md) for notes.

## Tradeoffs & Limitations

- **Chunk size tradeoff:** Both configurations achieved `recall@3 = 1.00`, but `MRR` separated them (`1.00` vs `0.97`). Smaller 500-character chunks produced more focused embeddings and higher top-1 ranking, at the cost of storing and embedding more chunks (`125` vs `51`) and giving the LLM less surrounding context per chunk.
- **File-level vs span-level eval:** The eval set checks whether the expected filename appears in top-k so two chunk sizes can be compared cleanly. Across only 3 distinct documents, this is an easier bar than checking whether the exact answering sentence is inside the retrieved chunk.
- **Small local model strictness:** With `llama3.2:3b`, strict grounding prompts ("answer only from context, otherwise say I don't know") prevented hallucinations on out-of-domain questions (e.g. pizza recipes), but occasionally caused overly strict refusals even when relevant chunks were retrieved—a concrete example of a generation failure rather than a retrieval failure.
- **Out of scope:** Hybrid search (BM25 + vector), cross-encoder reranking, LLM-as-a-judge answer grading, and web UI were intentionally left out to keep the core pipeline small and readable.

## Project Structure

```text
data/                  # Local MCP specification markdown corpus
docs/                  # Project plan and chunk-size comparison notes
eval/questions.json    # 20-question retrieval golden set
src/rag_evals/
  load.py              # Load markdown documents
  chunk.py             # Fixed-size overlapping character chunker
  embed.py             # Sentence-transformer model loader
  store.py             # Persistent ChromaDB upsert per collection
  retrieve.py          # Top-k similarity search
  generate.py          # Grounded prompt builder, Ollama chat, citations
  eval.py              # Eval loader, recall@k, MRR
  telemetry.py         # OpenTelemetry console tracer setup
  __init__.py          # CLI entry point (eval comparison + traced ask)
tests/                 # Unit tests for chunking and retrieval metrics
```

## Milestones

- `v0.1.0` — Project scaffold, document loading, overlapping chunker
- `v0.2.0` — Local embeddings (`all-MiniLM-L6-v2`) and ChromaDB top-k retrieval
- `v0.3.0` — Grounded local generation (`llama3.2:3b`) with source citations
- `v0.4.0` — 20-question eval set, `recall@k` / `MRR`, chunk-size comparison
- `v1.0.0` — OpenTelemetry tracing, `pytest` coverage, portfolio README
