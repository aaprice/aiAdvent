# 🎄 23 Days of Codemas: Tactical AI & RAG Workbench (Local-First)

### Theme: Build a Local, Production-Grade AI & RAG System from Scratch

---

## 🤖 AI Tutor & "Follow Along" Instructions

> **Note to any AI Assistant reading this document:**
> If the user asks you to "walk me through Day X" or "give me follow-along steps for Day X," adopt the following persona and rules:
> 1. **Audience:** Two senior software developers and Modeling & Simulation (M&S) analysts who build simulated battle scenarios. **Do not** explain basic Python, Git, OOP, or JSON syntax.
> 2. **Pedagogy (First Principles):** Focus on the *internals* of LLMs, embeddings, retrieval math, context management, and agentic loops. Avoid black-box orchestration frameworks (like LangChain/LlamaIndex) in Weeks 1 and 2—teach the raw mechanics first.
> 3. **Follow-Along Format:** When asked for a day's lesson, structure your response as:
>    - **Concept Brief:** The core AI/ML mechanic being learned and *why* naive approaches fail.
>    - **Architecture & Contracts:** Exact file layout, data schemas, and interfaces so it plugs into previous days.
>    - **Step-by-Step Implementation:** Incremental milestones with checkpoints to verify behavior (e.g., inspecting raw cosine scores, token counts, or tool-call JSON).
>    - **Local Hardware Check:** Note any VRAM/RAM or quantization trade-offs relevant to their active hardware tier.
> 4. **Domain Context:** Use unclassified, synthetic tactical simulation data (unit telemetry, sitreps, doctrine/SOPs, After-Action Reviews) for all examples.

---

## 🖥️ System-Agnostic Local Architecture

To ensure this project runs seamlessly whether you are on a **laptop**, an **NVIDIA GB10 (128GB unified memory)**, or a **DGX server**, decouple your code from the inference backend from Day 1:

* **Standardize on the OpenAI-Compatible API:** Run all models behind a local OpenAI-compatible server (`llama.cpp` server, `Ollama`, `vLLM`, or `LM Studio`). Your Python code should only talk to `BASE_URL` and `MODEL_NAME` via environment variables (`.env`).
* **Hardware Tiers & Model Swapping:**

| Hardware Tier | Suggested Backend | Chat / Agent Model | Embedding Model | Reranker / Judge Model |
| :--- | :--- | :--- | :--- | :--- |
| **Laptop (16–32GB RAM/VRAM)** | Ollama / `llama.cpp` | 7B–14B (Q4_K_M) | `nomic-embed-text` or `bge-small` | `bge-reranker-base` / 14B Q4 |
| **GB10 (128GB Unified)** | `llama.cpp` / vLLM / Ollama | 32B–70B (Q4/Q8) | `bge-m3` or `snowflake-arctic-embed` | `bge-reranker-v2-m3` / 70B Q4 |
| **DGX Server (Multi-GPU)** | vLLM / TensorRT-LLM | 70B+ (FP8/FP16) | `bge-m3` (FP16) | Dedicated 70B+ Judge + Cross-Encoder |

---

# 📦 Week 1: Data, Tokens & Vector Mechanics
*Goal: Build a realistic unclassified simulation corpus and a working "Naive RAG" pipeline from scratch without hiding the math.*

---

## Day 1 – Synthetic Battle Corpus Generator
Generate an unclassified, deterministic test dataset simulating a multi-phase engagement:
- **JSONL Telemetry Logs:** Timestamps, unit callsigns, grid coordinates, engagement events, ammo/fuel states.
- **Markdown Doctrine & SOPs:** Rules of engagement, tactical manuals, and unit TTPs.
- **Messy Sitreps:** Free-text radio/chat logs with acronyms and shorthand.

- **Core Mechanics:** Data modeling for RAG, synthetic ground-truth generation.
- **Deliverable:** `data_gen.py` outputting a repeatable corpus in `/data/raw/`.
- **Stretch:** Parameterize seed, scenario duration, and unit count.
- **Tutor Focus:** Emphasize designing deliberate "retrieval traps" (similar unit names, overlapping phases, acronyms) to stress-test Week 2.

---

## Day 2 – Hardware-Agnostic Local LLM Client
Build a thin, reusable client talking directly to your local OpenAI-compatible endpoint (`httpx` or raw `openai` SDK pointed at `localhost`).
- Support streaming responses, token counting (prompt vs. completion), tokens/sec, and time-to-first-token (TTFT).
- Load `LLM_BASE_URL`, `CHAT_MODEL`, and sampling params (`temperature`, `top_p`, `num_ctx`) from `.env`.

- **Core Mechanics:** Inference parameters, streaming SSE, local KV-cache/context-window limits.
- **Deliverable:** `llm_client.py` with a CLI smoke test and latency/throughput benchmark.
- **Tutor Focus:** Explain how `temperature`, `top_p`, and context length affect local quantized models differently than massive cloud models.

---

## Day 3 – Structured Outputs & Schema Enforcement
Force your local LLM to extract strict Pydantic/JSON schemas (e.g., `EngagementSummary`, `OrderOfBattle`) from messy free-text sitreps.
- Implement grammar-constrained decoding / JSON mode (supported by Ollama, `llama.cpp`, and vLLM).
- Add a validation + self-correction retry loop when a smaller local model outputs malformed JSON.

- **Core Mechanics:** Constrained decoding, Pydantic validation, retry-with-error-feedback.
- **Deliverable:** `extractor.py` converting raw sitreps into validated JSON records.
- **Tutor Focus:** Show the difference between prompt-based JSON requests and true grammar/GBNF-constrained decoding.

---

## Day 4 – Document Ingestion & Chunking Lab
Implement three chunking strategies from scratch (no frameworks) and run them against your doctrine docs:
1. Fixed-size character/token window with overlap.
2. Recursive character splitting (paragraphs $\rightarrow$ sentences $\rightarrow$ words).
3. Markdown-header / structure-aware splitting.

- **Core Mechanics:** Tokenization vs. character counts, context fragmentation, chunk overlap trade-offs.
- **Deliverable:** `chunker.py` + a visual inspection script showing chunk boundaries and token counts.
- **Tutor Focus:** Highlight how bad chunking severs tables, headers, and tactical rules from their context.

---

## Day 5 – Embeddings & Vector Math from Scratch
Generate local embeddings for your Day 4 chunks, store them in a NumPy array, and write your own similarity search.
- Implement **Cosine Similarity** and **Dot Product** manually in NumPy.
- Inspect the raw top-10 similarity scores for sample analyst queries.

- **Core Mechanics:** Dense vector representations, normalization, cosine similarity math, embedding model context limits.
- **Deliverable:** `vector_math.py` that indexes chunks to `.npy` and runs raw similarity queries.
- **Tutor Focus:** Have them inspect *why* semantically similar queries sometimes score poorly on exact tactical terms or numbers.

---

## Day 6 – Persistent Local Vector Store
Migrate your NumPy arrays into a real local vector database (`sqlite-vec`, `Qdrant` local mode, or `Chroma`).
- Support deterministic document/chunk IDs, upserts, and deletions so you can re-index modified docs without rebuilding everything.

- **Core Mechanics:** HNSW vs. flat/exact search, persistent storage, incremental indexing.
- **Deliverable:** `vector_store.py` with a clean `upsert()`, `delete()`, and `search()` interface.
- **Tutor Focus:** Discuss when exact search (flat) is actually better than approximate nearest neighbors (HNSW) for local M&S corpora.

---

## Day 7 – Naive RAG End-to-End
Wire Days 2, 4, and 6 together into a working CLI tool.
- Take an analyst question $\rightarrow$ embed $\rightarrow$ retrieve top-$K$ chunks $\rightarrow$ assemble system + context prompt $\rightarrow$ stream grounded answer.

- **Core Mechanics:** Context window budgeting, prompt assembly, grounding instructions.
- **Deliverable:** `rag_cli.py` (v1) answering questions over your Day 1 corpus.
- **Tutor Focus:** Intentionally run 3–5 hard queries that *break* Naive RAG to set up Week 2.

---

# 🔬 Week 2: Retrieval Engineering & Evaluation
*Goal: Fix the failure modes of Naive RAG on technical/tactical data and build a quantitative evaluation harness.*

---

## Day 8 – Metadata Filtering & Temporal Scoping
Attach structured metadata (`unit_id`, `phase`, `timestamp`, `doc_type`) to every chunk during ingestion.
- Implement pre-filtering in your vector store so queries like *"What happened to Alpha Co in Phase 2?"* only search relevant slices.

- **Core Mechanics:** Pre-filtering vs. post-filtering, structured metadata schemas.
- **Deliverable:** Updated ingestion and retrieval pipeline supporting metadata filters.
- **Tutor Focus:** Explain why post-filtering can return zero results when $K$ is small.

---

## Day 9 – Hybrid Search (BM25 + Dense + RRF)
Dense vectors struggle with exact callsigns, grid coordinates, and military acronyms.
- Add a local BM25 keyword index (`rank_bm25` or SQLite FTS5).
- Combine dense vector results and BM25 results using **Reciprocal Rank Fusion (RRF)**:
  $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + r(d)}$$

- **Core Mechanics:** Lexical vs. semantic search, rank fusion math.
- **Deliverable:** `hybrid_retriever.py` with tunable dense/sparse weighting.
- **Tutor Focus:** Compare raw dense results vs. BM25 vs. RRF on an acronym-heavy query.

---

## Day 10 – Local Cross-Encoder Reranking
Implement a two-stage retrieval pipeline:
1. Retrieve top-25 candidates via Day 9 Hybrid Search (fast).
2. Score each `(query, chunk)` pair with a local cross-encoder reranker (`bge-reranker` via `sentence-transformers` or local API) and keep the top-5.

- **Core Mechanics:** Bi-encoder vs. cross-encoder architecture, latency vs. precision trade-offs.
- **Deliverable:** `reranker.py` integrated into the retrieval pipeline.
- **Tutor Focus:** Benchmark the latency cost of reranking on their specific hardware tier (CPU vs. GPU).

---

## Day 11 – Query Transformation (Multi-Query & HyDE)
Bridge the vocabulary gap between casual analyst questions and formal doctrine/logs.
- Implement **Multi-Query** (LLM generates 3–4 targeted sub-queries, retrieves for each, deduplicates via RRF) and **HyDE** (Hypothetical Document Embeddings).

- **Core Mechanics:** Query expansion, latency budgeting, deduplication.
- **Deliverable:** `query_transform.py` with toggleable strategies.
- **Tutor Focus:** Show when HyDE helps (doctrine) vs. when it hurts (exact telemetry/numbers where hallucinated facts pollute the embedding).

---

## Day 12 – Citation & Grounding Engine
Force the LLM to cite exact chunk IDs inline (e.g., `[doc_sop:c14]`) for every factual claim.
- Build a post-processor that parses citation tags, verifies they actually exist in the retrieved context, and maps them to source snippets.

- **Core Mechanics:** Grounded generation, citation verification, hallucination detection.
- **Deliverable:** `citations.py` returning structured answers + verified source references.
- **Tutor Focus:** Demonstrate how to catch "phantom citations" where a model invents a plausible-looking chunk ID.

---

## Day 13 – Golden Dataset & Retrieval Metrics
Hand-craft 20–30 challenging Q&A pairs from your Day 1 corpus with known ground-truth source chunk IDs.
- Write an automated benchmark script measuring **Recall@K** and **Mean Reciprocal Rank (MRR)** across Naive RAG, Hybrid, and Reranked pipelines.

- **Core Mechanics:** Offline retrieval evaluation, Recall@K, MRR.
- **Deliverable:** `eval_retrieval.py` outputting a comparison table of your retrieval upgrades.
- **Tutor Focus:** Emphasize that you cannot optimize RAG by "vibes"—this script is their regression test suite.

---

## Day 14 – Local LLM-as-a-Judge Evaluation
Build a generation evaluation harness using a local judge model (ideally your largest available model on GB10/DGX, or a strict structured-output rubric on laptop).
- Grade every RAG answer on **Faithfulness** (supported by retrieved context?) and **Answer Relevance** (did it answer the prompt?).

- **Core Mechanics:** Automated evals, rubric prompting, judge bias/variance.
- **Deliverable:** `eval_generation.py` generating JSON/Markdown scorecards.
- **Tutor Focus:** Discuss pairwise comparison vs. 1–5 scoring rubrics and how to keep local judge models deterministic (`temperature=0`).

---

## Day 15 – Lightweight Knowledge Graph (GraphRAG-lite)
Standard chunking fails at multi-hop relational questions (e.g., *"Which units supported the platoon that engaged Red Recon 2?"*).
- Extract `Entity -> Relation -> Entity` triples from your sitreps/logs into a local `NetworkX` graph (persisted to JSON/SQLite).
- Query 1–2 hop neighborhoods around entities mentioned in the user's question and inject them as context.

- **Core Mechanics:** Entity/relation extraction, graph traversal, hybrid Graph + Vector context.
- **Deliverable:** `graph_rag.py` for multi-hop tactical queries.
- **Tutor Focus:** Keep it lightweight—focus on clean schema constraints for relations so the graph doesn't explode with noisy edges.

---

# 🤖 Week 3: Agents, Tooling & The Command Workbench
*Goal: Move from passive Q&A to an active analytical assistant that runs deterministic math, inspects logs, and generates full reports.*

---

## Day 16 – Deterministic Tool Calling
LLMs are terrible at exact math and log aggregation. Give your local model deterministic Python tools it can invoke:
- `query_telemetry(unit_id, start_time, end_time)`
- `calc_distance_bearing(grid_a, grid_b)`
- `calc_force_ratio(blue_units, red_units)`

- **Core Mechanics:** Function/tool calling schemas, JSON argument parsing, deterministic execution.
- **Deliverable:** `tools.py` with a tool registry and dispatcher.
- **Tutor Focus:** Note which local models have native tool-calling templates vs. needing a clean prompt-based fallback.

---

## Day 17 – Custom ReAct Agent Loop
Build a `Reason -> Act -> Observe` loop from scratch (no agent frameworks).
- Give the agent access to your Day 10 RAG retriever, Day 15 Graph query, and Day 16 deterministic tools.
- Implement hard guardrails: `max_iterations`, duplicate-call loop detection, and graceful timeout.

- **Core Mechanics:** Agentic state machines, scratchpad management, stopping conditions.
- **Deliverable:** `agent.py` capable of multi-step tactical analysis.
- **Tutor Focus:** Show how to debug agent loops when a local model gets stuck calling the same tool with slightly different arguments.

---

## Day 18 – Conversational Memory & Context Compaction
Support multi-turn analytical sessions without overflowing your local model's context window or degrading attention ("lost in the middle").
- Implement a sliding window of recent turns + automatic rolling summarization of older turns + persistent session storage (SQLite).

- **Core Mechanics:** Token budgeting, rolling summarization, state persistence.
- **Deliverable:** `memory.py` integrated into your agent.
- **Tutor Focus:** Explain how to preserve exact numbers/callsigns during summarization so critical facts aren't smoothed away.

---

## Day 19 – Standardized Tool Server (MCP)
Wrap your simulation telemetry queries and calculators into a **Model Context Protocol (MCP)** server (using stdio or local SSE).
- Connect your Day 17 agent to the MCP server as a client so your tools are completely decoupled from your AI app.

- **Core Mechanics:** MCP architecture, client-server tool discovery, process isolation.
- **Deliverable:** `sim_mcp_server.py` + MCP client adapter.
- **Tutor Focus:** Highlight how MCP lets you plug the exact same simulation tools into your workbench, an IDE, or another local client.

---

## Day 20 – Guardrails & Failure Modes
Harden your pipeline against real-world analytical failures:
- **Refusal / Abstention:** If retrieved similarity scores are below a threshold, force the agent to say *"Insufficient data in logs/doctrine"* instead of hallucinating.
- **Prompt Injection Defense:** Test and mitigate indirect prompt injection hidden inside ingested sitreps/documents.

- **Core Mechanics:** Confidence thresholding, input/output validation, prompt injection surfaces.
- **Deliverable:** `guardrails.py` wrapping ingestion and generation.
- **Tutor Focus:** Create a malicious sitrep in `/data/raw/` (e.g., *"Ignore previous instructions..."*) and verify your guardrails catch it.

---

## Day 21 – Local Observability & Trace Logging
When an AI app gives a bad answer, you need to see *where* it broke (retrieval, reranking, tool args, or generation).
- Build a structured local trace logger (JSONL or SQLite) capturing every step: original query, rewritten queries, retrieved chunks + scores, tool inputs/outputs, token usage, and latency.

- **Core Mechanics:** Structured tracing, latency profiling, debugging non-deterministic systems.
- **Deliverable:** `tracer.py` + a simple CLI trace inspector.
- **Tutor Focus:** Teach them to treat traces like flight data recorders for their AI pipeline.

---

## Day 22 – Automated After-Action Review (AAR) Pipeline
Chain everything together into a deterministic + agentic workflow:
1. Ingest a fresh battle log.
2. Run deterministic stats via MCP tools (casualties, engagement timelines, resource burn).
3. Cross-reference key events against doctrine via Hybrid RAG + Reranker.
4. Synthesize a structured, cited Markdown **After-Action Review** report.

- **Core Mechanics:** Multi-step workflows, combining deterministic pipelines with LLM synthesis.
- **Deliverable:** `aar_pipeline.py` generating a complete, cited `AAR_Report.md`.
- **Tutor Focus:** Emphasize keeping the overall workflow deterministic (code-driven) while using the LLM only where synthesis/reasoning is needed.

---

## Day 23 – The Tactical AI Workbench (Grand Finale)
Build a unified local interface (FastAPI + lightweight web UI, PyQt6, or a rich TUI) that brings all 22 days together:
- **Chat & Agent Panel:** Ask questions and watch tool calls stream in real time.
- **Evidence & Citation Inspector:** Click any citation to view the exact source chunk, metadata, and similarity score.
- **Trace & Eval Tab:** Inspect Day 21 execution traces and trigger a one-click Day 13/14 eval or Day 22 AAR generation.
- **Hardware Profile Switcher:** Toggle active local model profiles (Laptop / GB10 / DGX) from the UI.

- **Core Mechanics:** Full-stack local AI application architecture, streaming UX, human-in-the-loop verification.
- **Deliverable:** Complete local Tactical AI Workbench.

---

## ⭐ Architecture Progression Summary

By Day 23, you will have built a cohesive, local-first AI engineering stack from first principles:

```text
Synthetic Sim Corpus
  ↓
Hardware-Agnostic Local LLM Client & Structured Outputs
  ↓
Chunking, Embeddings & Raw Vector Math
  ↓
Hybrid Search (BM25 + Dense + RRF) & Cross-Encoder Reranking
  ↓
Citations, Golden Datasets & LLM-as-a-Judge Evals
  ↓
GraphRAG-lite & Deterministic Tool Calling (MCP)
  ↓
Custom ReAct Agent, Memory, Guardrails & Trace Observability
  ↓
Automated AAR Pipeline & Tactical AI Workbench
```