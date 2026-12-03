# Day 2: Hardware-Agnostic Local LLM Client

**Deliverable:** `llm_client.py` with a CLI smoke test and a latency/throughput benchmark
**Reference solution (tested against Ollama on the laptop):** `reference/day02/llm_client.py`
**Dependencies:** `pip install -r requirements.txt` (`httpx`, `python-dotenv`). Deliberately **no `openai` SDK**: today you look at the wire format directly.

---

## 1. Concept Brief

Every later day (extraction, RAG, judges, agents) calls through this file. It has three jobs, and naive clients get all three wrong.

**1. Be backend-agnostic, but honest about backend differences.**
"OpenAI-compatible" means the request and response *shape* match. It does not mean the *semantics* match:

| | llama-server | Ollama `/v1` |
|---|---|---|
| Context size | fixed at launch (`--ctx-size`), shared by all slots | per loaded model (default here: 32768). **`num_ctx` in a `/v1` request is ignored.** |
| `top_k`, `min_p` | honored | ignored |
| Reasoning stream field | `delta.reasoning_content` | `delta.reasoning` |
| Exact tokenizer endpoint | `POST /tokenize` | none |
| Overflowing the context | error, or context shift | **silently truncates the front of the prompt** |

That last row is the dangerous one. On Ollama, an over-long RAG prompt doesn't fail. Your system prompt and grounding instructions quietly vanish. So `NUM_CTX` in `.env` is not a server setting: it's a **budget your client enforces before sending**, and `info` verifies it against what the server actually loaded.

**2. Measure the right latency.** Generation has two phases with different bottlenecks:
- **Prefill:** process the whole prompt in parallel. This is compute-bound, fast (thousands of tok/s), and scales with prompt length. It determines **TTFT**.
- **Decode:** one token at a time, re-reading all weights plus the KV cache for every token. This is **memory-bandwidth-bound**, slow (tens of tok/s), and roughly flat across prompt sizes.

Reasoning models (Inkling, Qwen3) add a third quantity: **time to first *answer* token (TTFA)**. Reasoning tokens stream first, so TTFT looks great while the user waits a minute. Measure both.

**3. Count tokens from the server, not from guesses.** Prefer server-reported usage or timings. Fall back to counting chunks, and label it as an estimate. Character heuristics are badly wrong for this domain (see Milestone 4).

---

## 2. Architecture & Contracts

```
aiAdvent/
  .env                 # copy of .env.laptop or .env.workstation
  .env.laptop          # Ollama on the RTX 4050 6GB
  .env.workstation     # llama-server + Inkling 2 Mini (see setup.md)
  llm_client.py
```

`.env` contract (every later day reads these):
```ini
LLM_BASE_URL=http://127.0.0.1:8080/v1   # the ONLY backend-specific value
CHAT_MODEL=inkling-2-mini                # llama-server --alias / Ollama tag
TEMPERATURE=1.0
TOP_P=1.0
TOP_K=0            # optional; non-OpenAI
MIN_P=0.0          # optional; non-OpenAI
NUM_CTX=65536      # client-enforced budget; must equal the server's real n_ctx
MAX_TOKENS=8192
LLM_EXTRA_BODY={}  # JSON passthrough for backend-specific knobs
```

Public interface (freeze this, because Days 3–23 import it):
```python
cfg = LLMConfig.from_env()            # frozen dataclass
client = LLMClient(cfg)
res = client.stream_chat(messages, on_token=lambda kind, txt: ..., **overrides)  # kind ∈ {"reasoning","content"}
res = client.chat(messages, temperature=0.0, max_tokens=256)
res.text, res.reasoning, res.stats    # stats: GenStats (below)
client.count_tokens(text) -> (n, "exact"|"estimate")
client.check_budget(messages, max_tokens)   # raises ContextBudgetError
client.server_info() -> dict
```

```python
@dataclass
class GenStats:
    prompt_tokens: int | None
    completion_tokens: int | None     # INCLUDES reasoning tokens
    token_source: str                 # server_usage | server_timings | chunk_count_estimate
    ttft_s: float | None              # first token of any kind
    ttfa_s: float | None              # first ANSWER token
    total_s: float
    decode_tps: float | None
    prefill_tps: float | None         # only when the server reports timings
    reasoning_chars: int
    finish_reason: str | None         # "length" = you truncated it
```

---

## 3. Step-by-Step Implementation

### Milestone 1: Look at the raw wire first

Before writing any Python, look at what the server actually sends:
```powershell
# PowerShell 7.3+ (in Windows PowerShell 5.1, escape inner quotes as \")
curl.exe -N http://127.0.0.1:11434/v1/chat/completions -H "Content-Type: application/json" `
  -d '{"model":"gemma3:4b","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Say WILCO"}]}'
```
You'll see Server-Sent Events: `data: {json}` lines separated by blank lines, ending with `data: [DONE]`. Note three things:
- Each chunk is usually **one token**, so chunk count is a decent fallback token counter.
- With `include_usage`, the final chunk has `"choices": []` and a `usage` object.
- llama-server (and current Ollama) also attach a non-standard `timings` object with `prompt_per_second` and `predicted_per_second`. That's server-side ground truth, unaffected by your network and Python overhead.

### Milestone 2: Config and a raw SSE parser

```python
with self.http.stream("POST", f"{base_url}/chat/completions", json=body) as resp:
    for line in resp.iter_lines():
        if not line.startswith("data:"):
            continue                      # keep-alives, ": comments", "event:" lines
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        ...
```
Inside the loop, handle `usage`, `timings`, and each `choices[].delta`. Read both `reasoning_content` and `reasoning` so the same code works on both backends.

**Checkpoint:** `python llm_client.py smoke` streams text token by token and prints a stats line.

### Milestone 3: Timing instrumentation

```python
t0 = time.perf_counter()                 # monotonic; never time.time() for latency
...
if r_txt or c_txt:
    t_first = t_first or now; t_last = now
    st.ttft_s = st.ttft_s or now - t0
if c_txt:
    st.ttfa_s = st.ttfa_s or now - t0
...
st.decode_tps = (completion_tokens - 1) / (t_last - t_first)   # token #1 is produced by prefill
```

**Checkpoint (laptop, gemma3:4b, first call after idle):**
```
prompt=52 completion=128 (server_timings) | TTFT=56.89s ... prefill=2.8 tok/s
```
TTFT was 57 seconds on a 52-token prompt because **the model was loading into VRAM**. Ollama unloads idle models after 5 minutes. Lesson: every benchmark needs a warmup request, and in production you set `OLLAMA_KEEP_ALIVE` or keep llama-server resident.

Read the actual answer, too. The 4B model said Class III is "medical, food, shelter". It's fuel (POL). qwen3:8b decided "exploitation" meant *cyber* exploitation and invented a meaning for "LOGSTAT". Write both examples down. They're your motivation for Week 1's RAG: small local models have weak domain priors, so grounding isn't optional.

### Milestone 4: Token accounting and the context budget guard

```python
def count_tokens(self, text):
    # llama-server: exact, using the model's own tokenizer
    r = self.http.post(f"{self.root}/tokenize", json={"content": text})
    if r.status_code == 200: return len(r.json()["tokens"]), "exact"
    return int(len(text) / 1.8) + 1, "estimate"        # see measurement below

def check_budget(self, messages, max_tokens):
    n, how = self.count_tokens("\n".join(m["content"] for m in messages))
    n += 8 * len(messages)                               # chat-template markers
    if n + max_tokens > self.cfg.num_ctx: raise ContextBudgetError(...)
```

**Checkpoint, and the measurement behind that `1.8`:** the benchmark originally sized prompts using the usual chars/3.5 rule. Asking for "4096 tokens" of `comms_log.txt` produced:
```
prompt=7570  (server-reported)
```
That's **~1.9 chars/token**, because grids (`NV 3308 3760`), DTGs (`140530ZAPR31`), `#0012` IDs, and acronyms fragment into many tokens. A guard built on chars/3.5 would wave through a prompt nearly twice the budget, and Ollama would silently truncate it. When you can't count exactly, **round toward refusing**.

Then run `info`:
```
"backend": "ollama", "server_n_ctx": 32768
WARNING: NUM_CTX=8192 but server n_ctx=32768
```
The mismatch here is harmless (the client is stricter than the server). The reverse would not be.

### Milestone 5: Benchmark (prefill scaling, decode, and KV prompt cache)

`bench` builds prompts from your Day 1 `comms_log.txt` at several sizes. It puts a nonce at the **start** of the user turn to force a cold prefill, then sends the identical messages again to get a warm run.

**Checkpoint (laptop: RTX 4050 6GB, gemma3:4b Q4_K_M, Ollama):**
```
 target  cache | prompt  TTFT    decode     prefill
   256   cold  |   564   0.27s   54.0 t/s    2,293 t/s
   256   warm  |   564   0.13s   55.1 t/s
  1024   cold  |  1946   0.80s   51.9 t/s    2,591 t/s
  1024   warm  |  1946   0.10s   53.4 t/s
  4096   cold  |  7570   2.51s   51.8 t/s    3,141 t/s
  4096   warm  |  7570   0.16s   51.6 t/s
```
How to read it:
- **Cold TTFT scales linearly with prompt length**: about 0.33 ms per prompt token, at roughly 3K tok/s prefill.
- **Decode is flat** at about 52 tok/s whatever the prompt size. That's the bandwidth limit: each token re-reads about 3 GB of weights.
- **Warm TTFT collapses from 2.5s to 0.16s.** The server kept the KV cache for the shared prefix and only prefilled the new tokens. This is the most important number on the page for later days: **put stable content (system prompt, doctrine) first and variable content (the question, retrieved chunks) last.** Days 7, 17, and 18 should all be designed around keeping the prefix cacheable.

### Milestone 6: The reasoning-model trap (critical for Inkling)

The same benchmark with `qwen3:8b` and `--gen 64`:
```
!! budget exhausted while reasoning - no answer
prompt=350 completion=64 | TTFT=1.15s TTFA=-s | reasoning_chars=302 finish=length
```
All 64 tokens went to thinking, so the answer never arrived. `completion_tokens` **includes reasoning**. The smoke test shows the same effect in latency: TTFT was 32s, TTFA was 91s, and 3,300 characters of reasoning came before a 3-bullet answer.

Rules to take into Days 3–23:
- `max_tokens` for a reasoning model = reasoning budget + answer budget. Set it generously (the workstation profile uses 8192), and **always check `finish_reason == "length"`**.
- Control reasoning with the model's effort control (Inkling has `reasoning_effort`; try `LLM_EXTRA_BODY={"reasoning_effort":"low"}` with llama-server, which is untested). Don't do it by starving `max_tokens`.
- Report TTFA, not TTFT, as user-facing latency.

### Milestone 7: Sampling experiment

```powershell
python llm_client.py sample --n 4 --temperature 0
python llm_client.py sample --n 4 --temperature 1.2
```
**Checkpoint (gemma3:4b):**
```
temperature=0.0: 2/4 distinct outputs
temperature=1.2: 3/4 distinct outputs
  [2] RED Recon 2 is engaged at east coordinates 375342 ...
```
Two findings to discuss:
1. **`temperature=0` is not deterministic.** GPU kernels with batching and parallel reductions are not bitwise reproducible, so near-tied logits flip. For Day 14's judge, you'll need `seed`, a single slot, and *repeated runs with variance reporting*, not a temperature setting and hope.
2. **Every output got the subject wrong.** "B1 ... engaging RED Recon 2" became "RED Recon 2 is engaged", which drops *who* engaged. At 1.2, a hallucinated "east coordinates" appeared. Lossy paraphrase of who-did-what-to-whom is exactly why Day 3 uses schema extraction instead of free-text rewriting.

---

## 4. Tutor Focus: Why sampling and context behave differently on local quantized models

**Temperature and top-p.** Temperature divides the logits before softmax. A large cloud model is usually *sharply* peaked on domain text, so T=0.7 barely changes the result. A 4–8B Q4 model is flatter and less calibrated, so the same T moves much more probability into the tail. Quantization adds noise to the logits on top of that. The top-1 token is usually robust to it, but the *ranking of the tail* is not, and high temperature is precisely what samples from the tail. Practical consequences:
- `top_p` adapts to the distribution's *mass*. On a flat distribution, 0.95 admits hundreds of junk tokens.
- `min_p` (keep tokens with p ≥ min_p × p_max) adapts to the *peak*, so it holds up better on small models. llama-server honors it, and Ollama `/v1` ignores it.
- **Reasoning models invert the usual advice.** Inkling is tuned for T=1.0, top_p=1.0, top_k=0. Greedy decoding on reasoning models tends to cause the repetition and reasoning loops the Inkling model card warns about. For extraction, get determinism from **grammar constraints** (Day 3) and low reasoning effort, not from T=0.

**Context length.** The advertised maximum (1M for Inkling) is the limit of what the model was trained or extended to handle, not what fits or what works:
- **Fit:** the KV cache costs memory linearly in tokens (worked out below).
- **Quality:** retrieval accuracy degrades well before the limit ("lost in the middle"), and quantizing the KV cache (`q8_0`) costs a little more long-range recall.
- **Speed:** decode slows as the context fills, because each token re-reads the whole KV cache.

---

## 5. Local Hardware Check

### KV-cache arithmetic: do it by hand once

```
KV bytes/token = 2 (K and V) × attention layers × n_kv_heads × head_dim × bytes/element
```

**qwen3:8b on the laptop** (36 layers, 8 KV heads, head_dim 128, f16):
2 × 36 × 8 × 128 × 2 B = **144 KB/token**. At Ollama's 32K default that's **4.5 GB**, on top of about 5 GB of weights. Measured with `/api/ps`:
```
qwen3:8b  size 9.62 GiB  vram 3.78 GiB  ctx 32768
```
Only 39% is on the GPU, which is why it decoded at **10–14 tok/s against gemma3:4b's 52**. The cure is a smaller context (`OLLAMA_CONTEXT_LENGTH=8192`), not a smaller model. Try it and re-run `bench`.

**Inkling 2 Mini on the workstation.** This is derived from the architecture in the HF blog (hidden 2304, 24 query and 8 KV heads → head_dim 96; 5 of every 6 layers are sliding-window with a 1,024-token window; looping gives 48 layer visits, each with its own KV). These are back-of-envelope numbers, so verify them:
- Full-attention visits: 1 (layers 0–5) + 2 blocks × 3 loops (6–17) + 1 (18–23) = **8**
- Per token, q8_0 (~1.06 B/element): 2 × 8 × 96 × 1.06 × 8 visits ≈ **13 KB/token**
- 64K context ≈ **0.85 GB**. Sliding-window visits add a fixed ~70 MB (40 visits × 1,024 tokens).

If that holds, Inkling's hybrid attention makes long context *cheap*. Roughly 4.5 GB of free VRAM could hold well over 256K tokens, against the conservative 64K in `setup.md`. **Verify it:** llama-server prints the KV buffer size at startup (look for the `KV` / `kv_cache` size line in the log). Compare it with your hand calculation, then raise `--ctx-size` and `NUM_CTX` together. If llama.cpp doesn't implement SWA caching for this architecture, the real number will be much higher than the estimate, and the comparison will tell you so.

### Expected workstation numbers (to fill in)
Run `python llm_client.py --env .env.workstation bench --sizes 1024,8192,32768 --gen 512` and record the results:

| | Laptop (gemma3:4b) | Workstation (Inkling 2 Mini Q4) |
|---|---|---|
| Decode tok/s | 52 | ___ (Unsloth reports ~43 on L4, ~125 on RTX PRO 6000) |
| Prefill tok/s | ~3,000 | ___ |
| Cold TTFT @ 8K | ~2.7s (extrapolated) | ___ |
| Warm TTFT @ 8K | ~0.16s | ___ |
| TTFA, smoke test | = TTFT (no reasoning) | ___ (watch this one) |

Save these with `--json bench_workstation.json`. They're the baseline for Day 10 (reranker latency) and Day 17 (agent loop budget).

---

## 6. Done When

- [ ] `smoke` streams on both profiles (`--env .env.laptop`, `--env .env.workstation`)
- [ ] `info` shows the server's real `n_ctx` and warns on mismatch
- [ ] `bench` shows linear cold TTFT, flat decode, and a warm-cache TTFT collapse
- [ ] You've seen `finish=length` with no answer on a reasoning model and know why
- [ ] `ContextBudgetError` fires on an oversized prompt *before* the request is sent
- [ ] Your KV hand calculation for Inkling is compared against llama-server's startup log
