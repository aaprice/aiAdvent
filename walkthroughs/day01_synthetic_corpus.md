# Day 1: Synthetic Battle Corpus Generator

**Deliverable:** `data_gen.py` → a repeatable corpus in `data/raw/`
**Reference solution (tested):** `reference/day01/data_gen.py`. Write your own first and compare when stuck.
**Dependencies:** Python stdlib only.

---

## 1. Concept Brief

Every later day is measured against this corpus. Recall@K (Day 13), faithfulness (Day 14), and multi-hop graph queries (Day 15) only mean something if you know the **exact correct answer and its source** for each question. So today you build a **data generator with an answer key**, not just a pile of text.

The **retrieval traps** are what make this corpus useful. Three naive approaches fail without them:

| Naive approach | Why it fails |
|---|---|
| Ask an LLM to "write some sitreps" | Nondeterministic, no ground truth, and the text is too clean. LLM prose is idealized and contains no near-duplicates. Your eval harness would measure nothing. |
| Random text with no world model | Telemetry, sitreps, and doctrine don't agree with each other, so cross-referencing questions (Day 22's AAR) have no correct answer. |
| Clean, uniquely-named data | Naive RAG will score well on it, and you won't feel any of the Week 2 failure modes you're supposed to fix. |

The core design rule: **simulate first, render second.** A pure state machine produces facts. Separate renderers turn those facts into three "views" with very different retrieval properties:

```
                 ┌──────────────── simulate() ────────────────┐
  seed ─► world ─┤  units, phases, thresholds → events/states  ├─► ground_truth.jsonl
                 └───────┬──────────────┬──────────────┬──────┘
                         ▼              ▼              ▼
                 telemetry.jsonl   comms_log.txt   doctrine/*.md
                 (structured,      (messy free     (formal prose,
                  exact numbers)    text, aliases)  tables, headers)
```

Because each view renders the same underlying facts, any question has a known answer and a known set of source records.

### The traps (design these deliberately)

| Trap | Implementation | Which day it breaks |
|---|---|---|
| **Callsign collision** | "Alpha 1" exists in both 1-12 and 1-21. Only the `A/1-12 1PLT` alias disambiguates. | Day 5 dense retrieval, Day 8 metadata filters, Day 15 entity resolution |
| **Lexical near-miss** | Red Recon 2 / 12 / 21 | Day 9 BM25 tokenization (`2` vs `12`) |
| **Phase overlap** | Phase 2 starts before Phase 1 ends | Day 8 temporal scoping ("what happened in Phase 2?") |
| **Near-duplicate doctrine** | SOP-07 (RED < 20–25%) vs SOP-07A Phase 3 annex (RED < 30–35%) | Day 10 reranking, Day 12 citations. The model must pick the *applicable* rule. |
| **Format variance** | Grids in 8-digit, zoneless, or 6-digit form; times as `HHMMZ`, a full DTG, or `HH:MM`; numbers as `40%`, `4-0`, or `40 pct` | Day 3 extraction, Day 9 exact-match |
| **Missing reports** | About 30% of hourly LOGSTATs dropped | Day 20 abstention: "insufficient data" must be an acceptable answer |
| **Cross-view-only facts** | "When did D/1-21 go RED?" needs telemetry plus the *Phase 3* threshold | Day 16–17 tools plus doctrine retrieval |

---

## 2. Architecture & Contracts

```
aiAdvent/
  data_gen.py
  data/raw/
    telemetry.jsonl          # one record per line, keyed by rec_id
    comms_log.txt            # one message per line, keyed by #msg_id
    comms_msg_map.jsonl      # msg_id → (unit_id, event_id, rec_id). Hidden linkage, eval-only
    doctrine/
      opord_iron_lantern.md  # phase times + task org (the disambiguation table)
      sop_01_roe.md
      sop_07_logistics.md
      sop_07a_logistics_annex_p3.md
      ttp_breach.md
    ground_truth.jsonl       # the answer key
    traps.json               # catalogue of what you planted
    manifest.json            # params + sha256 per file + corpus hash
```

**Stable IDs are a contract.** Days 6, 12, and 13 depend on them. `rec_id` (`T000136`) and `msg_id` (`#0008`) must be deterministic, because citations like `[comms:#0008]` and golden-set source IDs point at them.

### Schemas

`telemetry.jsonl` uses one shared envelope with a `record_type` discriminator:
```json
{"rec_id":"T000001","ts":"2031-04-14T04:00:00Z","t_min":0,"record_type":"position",
 "unit_id":"A-1-12-P1","callsign":"Alpha 1","grid":"NV 1182 5443","heading_deg":117,
 "fuel_pct":98.3,"ammo_pct":100.0,"strength":4,"status":"GREEN"}
{"rec_id":"T000136","ts":"2031-04-14T05:10:00Z","t_min":70,"record_type":"engagement",
 "event_id":"E0001","unit_id":"B-1-21-P1","target_id":"OPFOR-RECON-12","target_callsign":"Red Recon 12",
 "target_grid":"NV 3472 3760","enemy_destroyed":0,"friendly_wia":2,"ammo_expended_pct":13.9}
```
Note what telemetry **does not** contain: a `phase` field and red-force positions. Real blue-force telemetry doesn't know the phase, so phase must be *inferred* from the OPORD. That inference is the Day 8 lesson.

`ground_truth.jsonl`:
```json
{"qid":"GT-0001","type":"engagement",
 "question":"Which friendly unit engaged Red Recon 12 at 0510Z and what was the BDA?",
 "answer":{"unit_id":"B-1-21-P1","enemy_destroyed":0,"friendly_wia":2},
 "sources":[{"file":"telemetry.jsonl","rec_id":"T000136"},{"file":"comms_log.txt","msg_id":"#0008"}]}
```
Question types are `engagement`, `threshold_crossing`, `doctrine`, and `temporal`. You'll add hand-crafted multi-hop questions on Day 13.

---

## 3. Step-by-Step Implementation

### Milestone 1: Determinism scaffolding (do this first)

Three rules:

1. **Fixed epoch.** `EPOCH = datetime(2031, 4, 14, 4, 0, tzinfo=timezone.utc)`. Never call `now()`.
2. **Independent RNG streams per subsystem.**
   ```python
   rng_world, rng_sim, rng_text = (random.Random(f"{seed}:{s}") for s in ("world", "sim", "text"))
   ```
   This way, rewording a sitrep template changes only the text stream and leaves the battle untouched. Your golden Q&A survives template edits. (String seeds are hashed with SHA-512 by `random.Random`, so they're stable across processes. They are *not* subject to `PYTHONHASHSEED`.)
3. **Byte-identical output across operating systems.** Open files with `newline="\n"`, call `json.dumps(..., sort_keys=True)`, and iterate in sorted or stable order. On Windows, the default text mode writes CRLF, so your corpus hash would differ from a Linux box running the same seed.

**Checkpoint:** Stub `main()` to write `manifest.json` containing the params and sha256 of each file. Run it twice with the same seed and diff the outputs. Make this your habit for the rest of the project.

### Milestone 2: World model

- **Phases** are fractions of the duration, chosen to overlap: P1 `[0, .35d]`, P2 `[.28d, .68d]`, P3 `[.62d, d]`.
- **Units** are generated from `(company, battalion, platoon)`. The callsign is `f"{company} {plt}"` and deliberately leaves out the battalion. That is the collision trap. A logistics unit (`Lifeline 9`) gives you resupply events.
- **Thresholds** are drawn once from `rng_world` and written **into the doctrine text**. The simulation then uses the same numbers to compute status. This makes doctrine and data mutually consistent, which is what makes Day 22's "cross-reference events against doctrine" answerable.

```python
@dataclass(frozen=True)
class Thresholds:
    amber: int   # SOP-07
    red: int     # SOP-07
    red_p3: int  # SOP-07A, Phase 3 only

def status_for(u, th, in_p3):
    low = min(u.fuel, u.ammo)
    red = th.red_p3 if in_p3 else th.red
    return "BLACK" if u.strength <= 0 else "RED" if low < red else "AMBER" if low < th.amber else "GREEN"
```

### Milestone 3: Simulation loop (`simulate()`, pure, no text)

Each tick does four things in a fixed order: move and burn fuel, run engagements (proximity < 6 km and p=0.35, at most one per blue unit per tick), resupply every 90 min (the neediest unit, with ties broken by `unit_id` so the order is deterministic), then status and a telemetry snapshot. The engagement and resupply records are appended after the snapshots and get their `rec_id` assigned then, so `rec_id` order equals chronological order.

**Checkpoint (seed 1337, defaults):**
```
records=684 engagements=24 comms_lines=101 gt=35
```
Inspect the status distribution: you want all of GREEN, AMBER, and RED present (we got 355/169/133). If nobody goes RED, the threshold questions are trivial, so tune the fuel burn (`0.9 %/km + 0.25 idle` in the reference).

Also check **at least one unit whose first RED happens only because of the SOP-07A threshold**. In the reference run, D/1-21 hits RED at 0745Z with ammo at 28.1%. That is RED under the Phase 3 threshold (35%) but only AMBER under SOP-07 (20%). This becomes one of your best eval questions, because a model that retrieves the wrong SOP gives a confidently wrong answer.

### Milestone 4: Messy renderer (`comms_log.txt`)

Render from events, never from the simulation's internal state. Draw the variance from `rng_text`:

```python
def alias(u, rng):
    forms = [u.callsign.upper(), f"{u.callsign[0]}{n}", f"{co} {words[n]}", u.callsign]
    if u.kind == "mech":
        forms.append(f"{u.parent} {n}PLT")   # the ONLY alias that disambiguates battalion
    return rng.choice(forms)
```

Sample output:
```
#0008 [0510Z] B/1-21 1PLT: TIC w/ Red Recon 12 vic 347376. 0x destroyed. 2x WIA cat B
#0009 [05:25] Bravo 1: troops in contact!! enemy recon element @ NV 3308 3760 ... BDA 1. NFTR
#0014 [0535Z] Bravo One LOGSTAT: CL III 72 pct CL V 3-4, amber
```
Look at `#0009`: you cannot tell from the text which Bravo 1 sent it. Only `comms_msg_map.jsonl` knows. That ambiguity is realistic and intentional.

**Gotcha we hit:** if you assign `msg_id` at emit time and sort chronologically afterwards, the IDs come out of order (`#0048` printed first). Collect the messages, sort them stably by `t_min`, *then* number them.

### Milestone 5: Doctrine renderer

The doctrine is Markdown with real structure (H1/H2/H3, tables, numbered lists), because Day 4's chunker needs headers and tables to sever. The OPORD contains the **task-org table** (unit_id ↔ callsign ↔ parent). That table is the only place in the corpus that resolves the collision trap, so if a chunker splits it from its header, entity resolution breaks.

### Milestone 6: Ground truth and traps

Generate the answer key from simulation state, not by parsing the rendered text:
- one `engagement` question per engagement, with sources = telemetry `rec_id` + comms `msg_id`
- one `threshold_crossing` question per unit (first RED), with sources = telemetry + the *applicable* SOP
- `doctrine` and `temporal` (phase-overlap) questions

`traps.json` is computed, not hand-written (for example, collisions come from grouping units by callsign), so it stays correct when you change `--blue`.

**Checkpoint:** Verify that every `msg_id` cited in the ground truth maps to the same `unit_id` as the answer (the reference script reports 0 linkage errors). Then read five ground-truth questions and try to answer them by grepping the raw files. If *you* can't, the question is broken, not hard.

### Milestone 7 (stretch): Parameterization
```powershell
python data_gen.py --seed 7 --duration 480 --blue 16 --red 8 --tick 5 --out data/raw_large
# records=1689 engagements=36 comms_lines=210 gt=56
```
With `--blue 16`, platoon 2s appear ("Alpha 2"), and collisions grow to 8 pairs. Keep the default seed-1337 corpus as your **frozen eval corpus**: commit `manifest.json` and treat a changed `corpus_sha256` as a breaking change to your golden set.

---

## 4. Local Hardware Check

Today is CPU-only and runs in well under a second. The relevant hardware question is corpus size against later days:

Measured sizes, converted at about **1.9 chars/token** (measured on Day 2; this text is roughly twice as dense as English prose):

| Corpus | telemetry.jsonl | comms_log.txt | doctrine/*.md |
|---|---|---|---|
| Default (8 blue, 360 min) | 175 KB ≈ **90K tokens** | 7 KB ≈ 3.5K tokens | 3.7 KB ≈ 2K tokens |
| Large (16 blue, 480 min) | 430 KB ≈ **225K tokens** | 14 KB ≈ 7K tokens | 4 KB ≈ 2K tokens |

What this tells you:
- **Comms and doctrine fit in context** on any tier. On Day 7, run a "stuff it all in" baseline against RAG. Stuffing will win on the default corpus, and that's a useful humbling result.
- **Telemetry never belongs in a prompt.** Even on the workstation (64K context), 90K tokens of JSON doesn't fit, and it would be a waste anyway. That's why Day 16 turns telemetry access into deterministic tools (`query_telemetry(...)`) instead of chunks.
- **The doctrine is deliberately small** (5 docs). Before Day 4, consider adding 3–5 longer SOPs (CASEVAC 9-line, fires coordination, a multi-page TTP) so the chunking lab has real material. Put them in `render_doctrine()` so they stay seeded and hashed.

---

## 5. Done When

- [ ] `python data_gen.py` twice gives identical `corpus_sha256`
- [ ] All three status levels plus at least one SOP-07A-only RED crossing exist
- [ ] `traps.json` lists at least 4 callsign collisions, 2 phase overlaps, and 1 near-duplicate doc pair
- [ ] Ground-truth → comms linkage check reports 0 errors
- [ ] You can personally answer 5 random GT questions from the raw files
