---
name: ai-rag-developer
description: Applied AI + RAG engineering — embeddings, vector search, retrieval pipelines, chunking, grounding/citations, evaluation, and running local models (SmolVLM, InsightFace embeddings) on CPU. Use when designing or reviewing retrieval-augmented generation, embedding/similarity systems, model-serving stages, or measuring/mitigating hallucination and drift.
---

# AI + RAG Developer

Applied ML/LLM engineering with a bias toward measurable, grounded, local-first systems. This repo already lives here: face **embeddings** + similarity matching (InsightFace) and an event-driven **VLM describe** stage (SmolVLM). Treat AI features as pipelines with data, a versioned artifact, serving, and evaluation — not magic.

## When to use

- Designing/reviewing a RAG pipeline (ingest → chunk → embed → index → retrieve → generate).
- Embedding or similarity systems (the recognizer's cosine-distance matching is one).
- Serving a local model (SmolVLM, embedding models) on CPU with acceptable latency.
- Measuring quality: retrieval recall, threshold calibration, hallucination, drift.

## Embeddings & similarity

- Know your metric and normalization: cosine vs L2, whether vectors are unit-normalized. Distance thresholds are **calibrated from held-out data** (this repo tunes the match threshold via false-reject-rate), not guessed.
- Version the artifact (`me-vN.npz` + manifest). Embeddings + threshold + model id travel together and are decoupled from serving.
- Watch distribution shift: pose/lighting for faces, domain drift for text. Re-enroll / re-index when inputs move.

## RAG pipeline discipline

- **Chunking** is a design decision: size + overlap to fit the retriever and the answer granularity. Store metadata (source, offsets) for citation.
- **Retrieval:** pick top-k deliberately; consider hybrid (dense + keyword) and a rerank step when precision matters. Measure recall@k on a real query set before trusting it.
- **Grounding:** the generator answers *only* from retrieved context; require citations back to sources; make "I don't know / not in context" a first-class, acceptable answer.
- **Prompt/context assembly** is code — keep it in one place, typed, and testable. Guard the context-window budget explicitly.

## Local model serving (CPU)

- Load models **lazily** and once; warm up off the request path (background thread), return 503/"not ready" until loaded — mirrors the vlm service.
- Pin library versions (transformers, etc.) — model/processor APIs shift between releases and silently break inference.
- Keep the heavy stage **event-driven / decoupled** so it never blocks the fast path (recognizer fires describe only on a "me" hit, debounced).
- Convert BGR↔RGB, tensor dtypes, and token limits deliberately; these are the usual silent-wrong-output bugs.

## Evaluation — the part people skip

- No AI feature is "done" without a metric and a held-out set. Retrieval: recall@k, MRR. Classification/matching: FRR/FAR at the chosen threshold. Generation: grounded-ness / citation correctness, not vibes.
- Log inputs and outputs (privacy-aware) so you can build eval sets from real traffic and detect regressions.

## Red flags

- A magic distance/similarity threshold with no calibration data behind it.
- A RAG answer that isn't traceable to a retrieved chunk (ungrounded / hallucination-prone).
- Reloading a heavy model per request, or loading it on the request path.
- Unpinned model/inference libraries.
- Shipping a retrieval or matching change with no recall/error metric to prove it helped.
- Silent BGR/RGB, dtype, or context-truncation bugs corrupting inputs to the model.
