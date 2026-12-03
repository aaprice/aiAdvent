"""Day 2 - Hardware-agnostic local LLM client (OpenAI-compatible, raw SSE, no SDK).

    python llm_client.py info                 # what is the server actually running?
    python llm_client.py smoke                # stream one answer + metrics
    python llm_client.py bench                # TTFT / prefill / decode vs prompt size, cold vs warm
    python llm_client.py sample --n 5         # output diversity at a given temperature
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import httpx
from dotenv import load_dotenv


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class LLMConfig:
    base_url: str          # e.g. http://127.0.0.1:8080/v1 (llama-server) or http://127.0.0.1:11434/v1 (Ollama)
    model: str
    api_key: str = "local"
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int | None = None       # non-OpenAI; llama-server honours it, Ollama /v1 ignores it
    min_p: float | None = None     # non-OpenAI; llama-server honours it
    num_ctx: int = 8192            # the budget THIS CLIENT enforces; must match the server's real n_ctx
    max_tokens: int = 1024
    timeout_s: float = 300.0
    extra_body: dict = field(default_factory=dict)  # backend-specific passthrough (e.g. reasoning controls)

    @classmethod
    def from_env(cls, env_file: str | None = ".env") -> "LLMConfig":
        if env_file:
            load_dotenv(env_file, override=False)
        opt = lambda k, f: f(os.environ[k]) if os.environ.get(k) else None
        return cls(
            base_url=os.environ["LLM_BASE_URL"].rstrip("/"),
            model=os.environ["CHAT_MODEL"],
            api_key=os.environ.get("LLM_API_KEY", "local"),
            temperature=float(os.environ.get("TEMPERATURE", 0.7)),
            top_p=float(os.environ.get("TOP_P", 1.0)),
            top_k=opt("TOP_K", int),
            min_p=opt("MIN_P", float),
            num_ctx=int(os.environ.get("NUM_CTX", 8192)),
            max_tokens=int(os.environ.get("MAX_TOKENS", 1024)),
            timeout_s=float(os.environ.get("LLM_TIMEOUT_S", 300)),
            extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY") or "{}"),
        )


# --------------------------------------------------------------------------- results
@dataclass
class GenStats:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    token_source: str = "none"          # server_usage | server_timings | chunk_count_estimate
    ttft_s: float | None = None         # first token of ANY kind (reasoning or answer)
    ttfa_s: float | None = None         # first ANSWER token - what the user actually waits for
    total_s: float = 0.0
    decode_tps: float | None = None
    prefill_tps: float | None = None    # only when the server reports timings (llama-server)
    reasoning_chars: int = 0
    finish_reason: str | None = None


@dataclass
class ChatResult:
    text: str
    reasoning: str
    stats: GenStats


class ContextBudgetError(RuntimeError):
    pass


# --------------------------------------------------------------------------- client
class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.root = cfg.base_url.removesuffix("/v1")  # non-OpenAI endpoints live at the server root
        self.http = httpx.Client(timeout=httpx.Timeout(cfg.timeout_s, connect=5.0),
                                 headers={"Authorization": f"Bearer {cfg.api_key}"})

    # ---- token accounting -------------------------------------------------
    def count_tokens(self, text: str) -> tuple[int, str]:
        """Exact count via llama-server /tokenize when available; otherwise a labelled estimate."""
        try:
            r = self.http.post(f"{self.root}/tokenize", json={"content": text}, timeout=10)
            if r.status_code == 200 and "tokens" in r.json():
                return len(r.json()["tokens"]), "exact"
        except (httpx.HTTPError, ValueError):
            pass
        # Conservative: radio logs full of grids/DTGs/acronyms measure ~1.9 chars/token, not prose's ~4.
        return int(len(text) / 1.8) + 1, "estimate"

    def check_budget(self, messages: list[dict], max_tokens: int) -> int:
        n, how = self.count_tokens("\n".join(m["content"] for m in messages))
        n += 8 * len(messages)  # chat-template role/marker overhead (rough)
        if n + max_tokens > self.cfg.num_ctx:
            raise ContextBudgetError(f"prompt ~{n} ({how}) + max_tokens {max_tokens} > num_ctx {self.cfg.num_ctx}")
        return n

    # ---- server introspection --------------------------------------------
    def server_info(self) -> dict:
        info: dict = {"base_url": self.cfg.base_url, "configured_num_ctx": self.cfg.num_ctx}
        try:
            info["models"] = [m["id"] for m in self.http.get(f"{self.cfg.base_url}/models", timeout=10).json()["data"]]
        except (httpx.HTTPError, KeyError, ValueError) as e:
            info["models_error"] = str(e)
        try:  # llama-server
            r = self.http.get(f"{self.root}/props", timeout=5)
            if r.status_code == 200:
                p = r.json()
                info["backend"] = "llama-server"
                info["server_n_ctx"] = p.get("default_generation_settings", {}).get("n_ctx") or p.get("n_ctx")
                return info
        except (httpx.HTTPError, ValueError):
            pass
        try:  # Ollama: context is per *loaded* model, visible in /api/ps
            r = self.http.get(f"{self.root}/api/ps", timeout=5)
            if r.status_code == 200:
                info["backend"] = "ollama"
                for m in r.json().get("models", []):
                    if m["name"].startswith(self.cfg.model):
                        info["server_n_ctx"] = m.get("context_length")
                        info["vram_bytes"] = m.get("size_vram")
        except (httpx.HTTPError, ValueError):
            pass
        return info

    # ---- generation -------------------------------------------------------
    def _body(self, messages, stream: bool, **ov) -> dict:
        c = self.cfg
        body = {"model": c.model, "messages": messages, "stream": stream,
                "temperature": ov.get("temperature", c.temperature), "top_p": ov.get("top_p", c.top_p),
                "max_tokens": ov.get("max_tokens", c.max_tokens)}
        if stream:
            body["stream_options"] = {"include_usage": True}  # final chunk carries usage
        for k in ("top_k", "min_p", "seed"):
            v = ov.get(k, getattr(c, k, None))
            if v is not None:
                body[k] = v
        return body | c.extra_body | ov.get("extra_body", {})

    def stream_chat(self, messages: list[dict], on_token: Callable[[str, str], None] | None = None,
                    check_budget: bool = True, **overrides) -> ChatResult:
        """Stream via raw SSE. on_token(kind, text) with kind in {"reasoning", "content"}."""
        if check_budget:
            self.check_budget(messages, overrides.get("max_tokens", self.cfg.max_tokens))
        st, text, reasoning = GenStats(), [], []
        n_chunks, t_first, t_last = 0, None, None
        t0 = time.perf_counter()
        with self.http.stream("POST", f"{self.cfg.base_url}/chat/completions",
                              json=self._body(messages, True, **overrides)) as resp:
            if resp.status_code != 200:
                resp.read()
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue                      # blank keep-alives, ": comments", "event:" lines
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    st.prompt_tokens = chunk["usage"].get("prompt_tokens")
                    st.completion_tokens = chunk["usage"].get("completion_tokens")
                    st.token_source = "server_usage"
                if t := chunk.get("timings"):     # llama-server extension: server-side truth
                    st.prompt_tokens, st.completion_tokens = t.get("prompt_n"), t.get("predicted_n")
                    st.prefill_tps, st.decode_tps = t.get("prompt_per_second"), t.get("predicted_per_second")
                    st.token_source = "server_timings"
                for ch in chunk.get("choices", []):
                    d = ch.get("delta", {})
                    now = time.perf_counter()
                    # llama-server: reasoning_content; Ollama: reasoning
                    r_txt = d.get("reasoning_content") or d.get("reasoning") or ""
                    c_txt = d.get("content") or ""
                    if r_txt or c_txt:
                        n_chunks += 1
                        t_first = t_first or now
                        t_last = now
                        st.ttft_s = st.ttft_s or now - t0
                    if r_txt:
                        reasoning.append(r_txt)
                        on_token and on_token("reasoning", r_txt)
                    if c_txt:
                        st.ttfa_s = st.ttfa_s or now - t0
                        text.append(c_txt)
                        on_token and on_token("content", c_txt)
                    st.finish_reason = ch.get("finish_reason") or st.finish_reason
        st.total_s = time.perf_counter() - t0
        st.reasoning_chars = sum(map(len, reasoning))
        if st.completion_tokens is None:
            st.completion_tokens, st.token_source = n_chunks, "chunk_count_estimate"  # ~1 token per SSE chunk
        if st.decode_tps is None and t_first and t_last and t_last > t_first and st.completion_tokens:
            st.decode_tps = (st.completion_tokens - 1) / (t_last - t_first)  # first token belongs to prefill
        return ChatResult("".join(text), "".join(reasoning), st)

    def chat(self, messages: list[dict], **overrides) -> ChatResult:
        return self.stream_chat(messages, None, **overrides)


# --------------------------------------------------------------------------- CLI
SYSTEM = "You are a concise tactical operations analyst. Use only information given to you."


def _printer(show_reasoning: bool):
    state = {"in_r": False}

    def on_token(kind, txt):
        if kind == "reasoning":
            if show_reasoning:
                if not state["in_r"]:
                    sys.stdout.write("\033[2m[thinking] ")
                    state["in_r"] = True
                sys.stdout.write(txt)
        else:
            if state["in_r"]:
                sys.stdout.write("\033[0m\n")
                state["in_r"] = False
            sys.stdout.write(txt)
        sys.stdout.flush()
    return on_token


def _fmt(st: GenStats) -> str:
    f = lambda v, p=2: "-" if v is None else f"{v:.{p}f}"
    warn = " !! budget exhausted while reasoning - no answer" if st.ttfa_s is None and st.finish_reason == "length" else ""
    return warn + (f"prompt={st.prompt_tokens} completion={st.completion_tokens} ({st.token_source}) | "
            f"TTFT={f(st.ttft_s)}s TTFA={f(st.ttfa_s)}s total={f(st.total_s)}s | "
            f"decode={f(st.decode_tps, 1)} tok/s prefill={f(st.prefill_tps, 1)} tok/s | "
            f"reasoning_chars={st.reasoning_chars} finish={st.finish_reason}")


def _corpus_prompt(approx_tokens: int, corpus: Path) -> str:
    text = corpus.read_text(encoding="utf-8") if corpus.exists() else "#0001 [0500Z] ALPHA 1: radio check over\n" * 50
    want = int(approx_tokens * 1.9)  # measured chars/token for this corpus; check 'prompt=' in the output
    return (text * (want // len(text) + 1))[:want]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default=".env")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    s = sub.add_parser("smoke"); s.add_argument("--show-reasoning", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--sizes", default="256,1024,4096")
    b.add_argument("--gen", type=int, default=128)
    b.add_argument("--corpus", type=Path, default=Path("data/raw/comms_log.txt"))
    b.add_argument("--json", type=Path, help="write raw results here")
    sm = sub.add_parser("sample")
    sm.add_argument("--n", type=int, default=5)
    sm.add_argument("--temperature", type=float)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

    client = LLMClient(LLMConfig.from_env(a.env))

    if a.cmd == "info":
        info = client.server_info()
        print(json.dumps(info, indent=2))
        if info.get("server_n_ctx") and info["server_n_ctx"] != client.cfg.num_ctx:
            print(f"WARNING: NUM_CTX={client.cfg.num_ctx} but server n_ctx={info['server_n_ctx']}")

    elif a.cmd == "smoke":
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "In three bullets: what is a LOGSTAT and why do Class III thresholds matter "
                                            "during an exploitation phase?"}]
        res = client.stream_chat(msgs, _printer(a.show_reasoning))
        print("\n\n" + _fmt(res.stats))

    elif a.cmd == "bench":
        rows = []
        # Warmup: the first request after idle includes loading weights into VRAM. Never benchmark it.
        client.chat([{"role": "user", "content": "ok"}], max_tokens=1)
        for size in map(int, a.sizes.split(",")):
            # A nonce at the START of the user turn busts the server's prefix cache -> a true cold prefill.
            # Sending the identical messages again -> warm run that reuses the cached KV for the prefix.
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"[nonce {time.perf_counter_ns()}]\n" + _corpus_prompt(size, a.corpus) +
                     "\n\nSummarize the single most significant engagement in the log above in one sentence."}]
            for label in ("cold", "warm"):
                res = client.stream_chat(msgs, max_tokens=a.gen, temperature=0.0)
                rows.append({"target_tokens": size, "cache": label, **asdict(res.stats)})
                print(f"{size:>6} {label:<4} | {_fmt(res.stats)}", flush=True)
        if a.json:
            a.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        cold = [r for r in rows if r["cache"] == "cold" and r["decode_tps"]]
        if cold:
            print(f"\nmedian decode tok/s (cold): {statistics.median(r['decode_tps'] for r in cold):.1f}")

    elif a.cmd == "sample":
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Rewrite as one clean sentence: 'B1 - contact east, RED Recon 2 IVO 375342, "
                                            "engaging. BDA 1 kills. req CASEVAC x2 urgent'"}]
        temp = a.temperature if a.temperature is not None else client.cfg.temperature
        outs = [client.chat(msgs, temperature=temp, max_tokens=200).text.strip() for _ in range(a.n)]
        for i, o in enumerate(outs, 1):
            print(f"[{i}] {o}")
        print(f"\ntemperature={temp}: {len(set(outs))}/{len(outs)} distinct outputs")


if __name__ == "__main__":
    main()
