# Local Coding Agent Setup: Inkling 2 Mini on an RTX 4000 Blackwell (24 GB)

The goal is a terminal coding agent that works like Claude Code, running fully on the work machine with no cloud model.

| Layer | Choice | Why |
|---|---|---|
| **Model** | Thinking Machines **Inkling 2 Mini** (Unsloth `UD-Q4_K_XL` GGUF, 17.6 GB) | Unsloth recommends this quant for 24 GB cards |
| **Inference server** | **llama.cpp `llama-server`** (Unsloth prebuilt, CUDA) | OpenAI-compatible API. Supports looped layers, speculative drafting and KV-cache quantization |
| **Agent harness** | **OpenCode** | The open-source CLI that works most like Claude Code: agentic file edits, shell, plan/build modes, `AGENTS.md` memory, MCP, custom slash commands, permission prompts |
| **Fallback harness** | **Pi** | Thinking Machines used Pi in their demos |
| **Backup model** | **Qwen3.8-27B** (Unsloth `UD-Q4_K_M`, 16.6 GB). See §7. | Apache 2.0 dense model with mature tool calling. One user reports about 57 tok/s with 131K context on this exact card. |

> **Check first:** confirm with IT or your AI policy that downloading open-weight models (Apache 2.0, with an acceptable-use policy) and running them locally is allowed. Nothing in this setup sends code off the machine.

---

## 1. What you're running

- **Inkling 2 Mini** (Thinking Machines Lab, released Nov 20, 2026). It is a looped-transformer MoE with about 26B total parameters and about 3–5B active per token (sources disagree on the exact number). It has a 1M context window, takes text and image input, and is licensed Apache 2.0.
- **It fits on 24 GB:** the 4-bit weights are 17.6 GB, plus 0.6 GB for the vision projector and 0.4 GB for the draft model. That leaves about 5 GB for KV cache. The 32 GB figure on the official card is for the native NVFP4 checkpoint, not the 4-bit GGUF.
- **Context in practice:** you won't get 1M tokens on 24 GB. Plan on **32K–64K** with a q8_0 KV cache, then tune (see §6).
- **Known behaviors to plan around** (from the model card and early reviews):
  - It can get stuck in **long reasoning loops**, especially when debugging. Lower the reasoning effort or cap output tokens.
  - It uses **a lot of tokens** (about 150K output tokens per agent task in one benchmark).
  - It **"may delete or overwrite files without confirmation."** → Keep OpenCode's permission prompts on (§4) and work in git.

---

## 2. Prerequisites (Windows)

1. **NVIDIA driver:** a recent Studio or Enterprise driver that supports Blackwell. Check it with `nvidia-smi`.
2. **Node.js 20+:** needed for OpenCode. Run `winget install OpenJS.NodeJS.LTS`.
3. **Python 3.10+:** needed only for the `hf` download CLI.
4. **Git**
5. Disk space: about 20 GB for models.

Folder layout used below:
```
C:\ai\
  llama.cpp\              # server binaries
  models\Inkling-2-Mini-GGUF\
  models\Qwen3.8-27B-GGUF\     # backup model (§7)
  start-inkling.ps1
  start-qwen.ps1               # backup launcher (§7)
```
Only one model is loaded at a time. 24 GB can't hold both, so both launchers use port 8080, and OpenCode switches between them by model name.

---

## 3. Install the inference server and model

### 3a. llama.cpp (Unsloth prebuilt with Inkling support)
```powershell
mkdir C:\ai; cd C:\ai
curl.exe -L -o llama.zip https://github.com/unslothai/llama.cpp/releases/download/b12649-mix-c7059d6/app-b12649-mix-c7059d6-windows-x64-cuda12-portable.zip
Expand-Archive llama.zip -DestinationPath llama.cpp
.\llama.cpp\llama-server.exe --version
```
- The CUDA 12 build covers RTX 20–50 series, including Blackwell. If it fails on your driver, use the `cuda13-portable` asset from the same release.
- Unsloth says its quants now load in **mainline** llama.cpp too (as of their Nov 23 update). Once upstream catches up, you can switch to the official `ggml-org/llama.cpp` releases.

### 3b. Download the model
```powershell
pip install -U huggingface_hub
hf download unsloth/Inkling-2-Mini-GGUF `
    Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-F16.gguf dspark-Inkling-2-Mini-Q8_0.gguf `
    --local-dir C:\ai\models\Inkling-2-Mini-GGUF
```
- `mmproj-F16.gguf` is the vision projector. You only need it if you want to paste screenshots. Skip it to free about 0.6 GB for context.
- `dspark-...Q8_0.gguf` is the draft model for speculative decoding. It speeds up generation by about 10–25%.

### 3c. Launcher script: `C:\ai\start-inkling.ps1`
```powershell
$M = "C:\ai\models\Inkling-2-Mini-GGUF"
& C:\ai\llama.cpp\llama-server.exe `
    --model       "$M\Inkling-2-Mini-UD-Q4_K_XL.gguf" `
    --model-draft "$M\dspark-Inkling-2-Mini-Q8_0.gguf" `
    --spec-type draft-dspark --spec-draft-n-max 2 --n-gpu-layers-draft 99 `
    --n-gpu-layers 99 `
    --ctx-size 65536 `
    --cache-type-k q8_0 --cache-type-v q8_0 `
    --jinja `
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 `
    --alias inkling-2-mini `
    --host 127.0.0.1 --port 8080
# Optional vision: add  --mmproj "$M\mmproj-F16.gguf"
```
Flag notes:
- `--jinja` uses the model's own chat template. **This is required for tool calling**, which the agent depends on.
- `--cache-type-k/v q8_0` roughly **doubles the context that fits** for a 3–7% speed cost.
- The sampling values (`temp 1.0, top-p 1.0, top-k 0, min-p 0`) are Unsloth's recommended settings. Keep them.
- `--host 127.0.0.1` keeps the server reachable only from this machine.

Smoke test:
```powershell
curl.exe http://127.0.0.1:8080/v1/models
```
You can also open http://127.0.0.1:8080 to use llama.cpp's built-in chat UI.

---

## 4. Install and configure OpenCode (the Claude Code equivalent)

```powershell
npm install -g opencode-ai
opencode --version
```

### Global config: `%USERPROFILE%\.config\opencode\opencode.json`
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "llamacpp": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "llama.cpp (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "inkling-2-mini": {
          "name": "Inkling 2 Mini (local)",
          "tool_call": true,
          "limit": { "context": 65536, "output": 16384 }
        },
        "qwen3.8-27b": {
          "name": "Qwen3.8 27B (local backup)",
          "tool_call": true,
          "limit": { "context": 131072, "output": 32768 }
        }
      }
    }
  },
  "model": "llamacpp/inkling-2-mini",
  "permission": {
    "edit": "ask",
    "bash": "ask",
    "webfetch": "deny"
  },
  "autoupdate": false
}
```
- To switch models, stop one launcher, start the other, and pick the matching model with `/models` in OpenCode. You can also set `"model"` to `llamacpp/qwen3.8-27b` to make the backup the default.
- `limit.context` must match `--ctx-size`. OpenCode uses it to decide when to compact the conversation, like `/compact` in Claude Code.
- `permission: ask` gives you the same approve/deny prompts as Claude Code. Given the model card's warning about overwriting files, **leave this on**, at least at first.
- `webfetch: deny` keeps the agent fully offline. Change it if your policy allows web access.
- `autoupdate: false` stops OpenCode from contacting npm on every launch.

### How Claude Code features map to OpenCode

| Claude Code | OpenCode |
|---|---|
| `claude` in a repo | `opencode` in a repo |
| `CLAUDE.md` | `AGENTS.md` (run `/init` to generate one) |
| `~/.claude/CLAUDE.md` | `~/.config/opencode/AGENTS.md` |
| Plan mode (Shift+Tab) | **Tab** switches between `plan` (read-only) and `build` agents |
| Slash commands / skills | Markdown files in `.opencode/command/` or `~/.config/opencode/command/` |
| Subagents | Custom agents in `.opencode/agent/*.md` |
| MCP servers | `"mcp": { ... }` block in `opencode.json` |
| `/compact`, `/clear` | `/compact`, `/new` |
| Undo edits | `/undo`, `/redo` (needs git) |
| `claude -p "..."` | `opencode run "..."` |

### Starter `AGENTS.md` (global)
Put this at `~/.config/opencode/AGENTS.md`. It counters the model's known weaknesses:
```markdown
# Working rules
- Read relevant files before editing. Make the smallest change that solves the task.
- Never delete files or run destructive commands (rm -rf, git reset --hard, force push) unless I explicitly ask.
- Prefer editing existing files over creating new ones.
- After changes, run the project's tests/linters and report results honestly.
- If you've tried the same fix twice without progress, stop and summarize what you know instead of looping.
- Keep reasoning focused; don't re-derive things already established.
```

---

## 5. Daily workflow

```powershell
# Terminal 1: start the model (leave it running)
C:\ai\start-inkling.ps1

# Terminal 2: work
cd C:\path\to\repo
git status            # always start from a clean tree; makes /undo and review safe
opencode
```
Tips:
- Start in **plan** mode for anything non-trivial, then press Tab to switch to **build** once the plan looks right. This matches the plan-then-act flow you use with Claude Code.
- Commit often. With a local model, cheap rollback is your safety net.
- If the model starts looping, press Esc, then `/compact` or `/new` and restate the task more narrowly.

---

## 6. Tuning for the RTX 4000 Blackwell 24 GB

Run `nvidia-smi -l 2` while the model is under load and adjust:

| Symptom | Fix |
|---|---|
| Out of memory at startup | Drop `--mmproj`, then lower `--ctx-size` to 49152 or 32768 |
| Want more context | Drop the draft model (saves about 0.4 GB) and try `--ctx-size 98304`. Because the 64 GB of system RAM gives headroom, `--n-cpu-moe N` can move N layers' experts to the CPU (frees VRAM, costs speed) |
| Endless thinking or slow answers | Lower the reasoning effort (below) and cap output with `limit.output` in the OpenCode config |
| Tool calls show up as plain text | Make sure `--jinja` is set, update the llama.cpp build, or try Pi (§7) |

**Reasoning effort** (the model supports `none` / `minimal` / `low` / `medium` / `high` (default) / `xhigh` / `max`). It is set through the chat template, so try adding this to the launcher:
```
--chat-template-kwargs '{\"reasoning_effort\":\"medium\"}'
```
*(Untested with llama-server. The documented route is the template's `reasoning_effort` field. Use `medium` or `low` for routine edits and `high` for hard debugging.)*

Expected speed: Unsloth measured about 43 tok/s on an L4 and about 125 tok/s on an RTX PRO 6000 with this quant. The RTX 4000 Blackwell should land between those, so it should feel responsive.

---

## 7. Backup model: Qwen3.8-27B

Switch to this if Inkling's tool calling doesn't work in OpenCode, if it keeps getting stuck in reasoning loops, or if it underperforms on your codebase.

### Why this one

| | Inkling 2 Mini | **Qwen3.8-27B** |
|---|---|---|
| Released | Nov 20, 2026 (two weeks old) | Aug 2026; Unsloth "Dynamic v3.1" re-quant on Nov 11 |
| Architecture | Looped MoE, ~26B total, ~3–5B active | **Dense 27B**: 64 layers, but only 16 use full attention (the rest are Gated DeltaNet linear-attention layers) |
| Context | 1M advertised | 262K native, up to 1M with YaRN |
| 4-bit file | 17.6 GB | 16.6 GB (`UD-Q4_K_M`) |
| KV cache cost | ~13 KB/token (estimated, see Day 2) | ~34 KB/token at q8_0, so 64K ≈ 2.1 GB and 128K ≈ 4.3 GB |
| Speculative decoding | Separate DSpark draft model | **MTP head built into the GGUF**, no extra file |
| Tool calling in llama.cpp | Unverified | Qwen-family tool-call format, well supported by llama.cpp `--jinja` and the main agent harnesses |
| Vision | Yes (mmproj) | Yes |
| License | Apache 2.0 + AUP | Apache 2.0 |
| Track record | Brand new, few independent reports | Widely run locally. Roundups through Nov 2026 list the Qwen 27B line as the top single-24GB-card coding pick. |

**Measured on your card:** a user in the Unsloth discussions ran `Q4_K_M` on an **RTX Pro 4000 Blackwell** at **~57 tok/s** with 131K context, q8_0 KV and MTP enabled (draft acceptance 0.83). For comparison, an RTX 3090 without MTP gets ~41 tok/s.

**Caveats:**
- Users report that 3.8 thinks **much** longer than Qwen3.6 on some tasks. Use the non-thinking or low-effort settings for routine edits.
- MTP helps at Q4 and above but can *slow things down* at Q2-level quants. Stay at Q4 or higher.
- Most community reports predate the Nov 11 re-quant, so re-download if you grabbed the files earlier.

### Download
```powershell
hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-Q4_K_M*" --local-dir C:\ai\models\Qwen3.8-27B-GGUF
# Optional vision: also include "mmproj*"
```
Quant choices for 24 GB:
- **`UD-Q4_K_M` (16.6 GB):** the recommended default. It leaves room for 128K context.
- `UD-Q4_K_XL` (17.7 GB): slightly better quality, with less room for context.
- `UD-Q5_K_M` (19.9 GB): better quality, but you'd have to drop to about 32K context.
- Q6 or higher won't fit with a useful context.

### Launcher: `C:\ai\start-qwen.ps1`
```powershell
$M = "C:\ai\models\Qwen3.8-27B-GGUF"
$GGUF = (Get-ChildItem $M -Recurse -Filter "*UD-Q4_K_M*.gguf" | Select-Object -First 1).FullName
& C:\ai\llama.cpp\llama-server.exe `
    --model "$GGUF" `
    --n-gpu-layers 99 `
    --ctx-size 131072 `
    --cache-type-k q8_0 --cache-type-v q8_0 `
    --flash-attn auto --kv-unified --parallel 1 `
    --spec-type draft-mtp --spec-draft-n-max 3 `
    --jinja `
    --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 `
    --alias qwen3.8-27b `
    --host 127.0.0.1 --port 8080
```
Flag notes:
- **`--spec-type draft-mtp`** turns on the built-in multi-token prediction. Spell it exactly like that, because `--spec-type mtp` crashes. To confirm MTP is active, look for a **draft acceptance** line in the server log. If it's missing, MTP isn't running and you'll get about 40 tok/s instead of 55+.
- **Sampling:** the model card's settings are `temp 1.0 / top_p 0.95 / top_k 20` for thinking and `temp 0.7 / top_p 0.8 / presence 1.5` for non-thinking. The `0.6` above is a middle ground commonly used for coding. If you see repetition, try the card's values.
- **Thinking on/off:** thinking is on by default. Qwen models normally turn it off with `--chat-template-kwargs '{\"enable_thinking\":false}'` (check that the 3.8 template still honors this key). You can also send `reasoning_effort` per request. For agent work, keep thinking on with a moderate effort, and keep it off for quick edits.
- If you run out of memory, lower `--ctx-size` to 65536 (saves ~2 GB) before dropping quant quality.
- If the Unsloth llama.cpp build doesn't support this model, use a current **mainline** `ggml-org/llama.cpp` CUDA release. Qwen3.8 (GGUF arch `qwen35`) has been supported there since August.

### Test both models the same way
Run the same small task on each model in a scratch repo, for example: "add a function and a test, then run the tests". Then compare:
1. Were the tool calls clean, or did they show up as plain text?
2. Tokens spent thinking, and wall-clock time to finish
3. Did it stop when done, or did it loop?

The Day 2 `llm_client.py bench` (profiles in `.env.workstation`) gives you the raw decode, prefill and TTFT/TTFA numbers for both.

---

## 8. Other fallbacks and alternatives

- **Pi coding agent:** Thinking Machines' own demos ran Inkling on Pi, so it's the safest bet if OpenCode's tool calling misbehaves. Point it at the same `http://127.0.0.1:8080/v1` endpoint. Unsloth's Qwen3.8 page also includes a Pi config.
- **Qwen3.6-35B-A3B (MoE):** a speed-first option. It's slightly weaker than the 27B models (SWE-bench Verified 73.4 vs 77.2 for Qwen3.6-27B, per Qwen) but much faster per token, because only ~3B parameters are active.
- **Devstral Small 2 (24B dense, ~14 GB at Q4):** the strongest non-Qwen option that fits. It's agent-tuned and leaves lots of room for context.
- **Llama App / `llama serve`:** the HF blog's one-liner, `llama serve -hf ggml-org/Inkling-2-Mini-GGUF:IQ4_NL`. It's simpler, but `IQ4_NL` targets 32 GB, so the Unsloth quant above is the better fit for 24 GB.
- **Ollama:** `ollama run inkling-2-mini` is reported to exist, but it uses the native NVFP4 build that asks for 32 GB+. Not recommended on this card.
- **Other harnesses:** Qwen Code (best with Qwen models), Aider (git-centric pair programming), Cline or Continue (VS Code). OpenCode is still the closest match to Claude Code.

---

## 9. Checklist

- [ ] IT/policy approval for local open-weight models
- [ ] Driver OK (`nvidia-smi`)
- [ ] llama.cpp Unsloth build extracted, `--version` works
- [ ] Model files downloaded (17.6 GB + 0.4 GB, plus 0.6 GB optional)
- [ ] `start-inkling.ps1` runs and `/v1/models` responds
- [ ] OpenCode installed, `opencode.json` and `AGENTS.md` in place
- [ ] Test task in a scratch git repo: "add a function + test, run the tests"
- [ ] Tune `--ctx-size` and reasoning effort based on VRAM and behavior
- [ ] Backup: Qwen3.8-27B `UD-Q4_K_M` downloaded, `start-qwen.ps1` runs, and the server log shows MTP draft acceptance
- [ ] Same test task run on both models, and the better one chosen as the default in `opencode.json`

## Sources
- [Unsloth: Inkling 2 Mini local guide](https://unsloth.ai/docs/models/inkling-2-mini)
- [Hugging Face blog: Welcome Inkling 2 Mini](https://huggingface.co/blog/inkling2mini)
- [DEV: Running Inkling 2 Mini on a 16/24 GB GPU](https://dev.to/alanwest/how-to-run-inkling-2-mini-locally-on-a-16-or-24-gb-gpu-card-says-32-gb-29oa)
- [Open-source CLI coding agents in 2026 (OpenCode, Qwen Code, etc.)](https://devopstales.github.io/ai/ai-coding-cli-comparison)
- [Sebastian Raschka: Using local coding agents](https://magazine.sebastianraschka.com/p/using-local-coding-agents?open=false)
- [Unsloth: Qwen3.8-27B GGUF (model card, quant sizes)](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
- [Unsloth discussion: MTP speeds incl. RTX Pro 4000 Blackwell report](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/discussions/12)
- [InsiderLLM: Best local coding models by VRAM tier](https://insiderllm.com/guides/best-local-coding-models-2026/)
- [Best local LLM for coding on 24GB VRAM](https://pactentia.com/blog/best-local-llm-for-coding-on-a-single-24gb-gpu)
