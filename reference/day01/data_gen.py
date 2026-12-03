"""Day 1 - Synthetic battle corpus generator (UNCLASSIFIED // FICTIONAL).

Generates a deterministic multi-phase engagement corpus:
  data/raw/telemetry.jsonl      structured unit telemetry + events
  data/raw/comms_log.txt        messy free-text radio/chat sitreps
  data/raw/doctrine/*.md        SOPs, TTPs, OPORD
  data/raw/ground_truth.jsonl   answer key (for Day 13 evals)
  data/raw/traps.json           catalogue of deliberate retrieval traps
  data/raw/manifest.json        params + sha256 of every file (determinism check)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

GEN_VERSION = "1.0"
EPOCH = datetime(2031, 4, 14, 4, 0, tzinfo=timezone.utc)  # fixed. Never datetime.now().
GRID_ZONE = "NV"  # fictional grid zone; 8-digit grid = 10 m precision in a 100 km box
OBJECTIVE_X = 62_000  # metres east; OBJ GRANITE

COMPANIES = ["Alpha", "Bravo", "Charlie", "Delta"]
BATTALIONS = ["1-12", "1-21"]
RED_TYPES = [("Recon", 2), ("Recon", 12), ("Mech", 1), ("Mech", 11), ("Arty", 3), ("Recon", 21)]
SPEED_KPH = {("BLUE", "mech"): 18, ("BLUE", "log"): 12,
             ("RED", "recon"): 8, ("RED", "mech"): 6, ("RED", "arty"): 0}


# --------------------------------------------------------------------------- world model
@dataclass(frozen=True)
class Phase:
    num: int
    name: str
    start_min: int
    end_min: int


@dataclass
class Unit:
    unit_id: str
    callsign: str
    side: str
    kind: str
    parent: str
    x: float
    y: float
    heading: float
    fuel: float = 100.0
    ammo: float = 100.0
    strength: int = 4
    status: str = "GREEN"


@dataclass(frozen=True)
class Thresholds:
    amber: int   # SOP-07: below this -> AMBER
    red: int     # SOP-07: below this -> RED
    red_p3: int  # SOP-07A: Phase 3 amended RED threshold (near-duplicate trap)


def build_phases(duration: int) -> list[Phase]:
    d = duration  # deliberately overlapping windows
    return [Phase(1, "Shaping", 0, int(d * 0.35)),
            Phase(2, "Breach", int(d * 0.28), int(d * 0.68)),
            Phase(3, "Exploitation", int(d * 0.62), d)]


def build_units(rng: random.Random, n_blue: int, n_red: int) -> list[Unit]:
    units: list[Unit] = []
    for i in range(n_blue):
        co, bn, plt = COMPANIES[i % 4], BATTALIONS[(i // 4) % 2], i // 8 + 1
        # Same callsign ("Alpha 1") exists in BOTH battalions -> collision trap.
        units.append(Unit(f"{co[0]}-{bn}-P{plt}", f"{co} {plt}", "BLUE", "mech", f"{co[0]}/{bn}",
                          rng.uniform(5_000, 15_000), rng.uniform(20_000, 80_000), 90.0))
    units.append(Unit("FSC-1-12-L9", "Lifeline 9", "BLUE", "log", "FSC/1-12", 8_000, 50_000, 90.0))
    for j in range(n_red):
        kind, num = RED_TYPES[j % len(RED_TYPES)]
        num += 100 * (j // len(RED_TYPES))
        # "Red Recon 2" / "Red Recon 12" / "Red Recon 21" -> lexical near-miss trap.
        units.append(Unit(f"OPFOR-{kind.upper()}-{num}", f"Red {kind} {num}", "RED", kind.lower(), "OPFOR",
                          rng.uniform(40_000, 70_000), rng.uniform(25_000, 75_000), 270.0))
    return units


def grid(x: float, y: float) -> str:
    return f"{GRID_ZONE} {int(x // 10):04d} {int(y // 10):04d}"


def ts(t_min: int) -> str:
    return (EPOCH + timedelta(minutes=t_min)).strftime("%Y-%m-%dT%H:%M:%SZ")


def active_phases(phases: list[Phase], t: int) -> list[int]:
    return [p.num for p in phases if p.start_min <= t <= p.end_min]


def status_for(u: Unit, th: Thresholds, in_p3: bool) -> str:
    if u.strength <= 0:
        return "BLACK"
    low = min(u.fuel, u.ammo)
    red = th.red_p3 if in_p3 else th.red
    return "RED" if low < red else "AMBER" if low < th.amber else "GREEN"


# --------------------------------------------------------------------------- simulation
def simulate(units, phases, th, duration, tick, rng):
    """Pure state machine: returns telemetry records + event list. No text rendering here."""
    records, events = [], []
    rec_n = ev_n = 0
    blue = [u for u in units if u.side == "BLUE"]
    red = [u for u in units if u.side == "RED"]
    p3_start = phases[2].start_min

    def rec(**kw):
        nonlocal rec_n
        rec_n += 1
        r = {"rec_id": f"T{rec_n:06d}", **kw}
        records.append(r)
        return r

    for t in range(0, duration + 1, tick):
        dt_h = tick / 60
        # 1. movement + fuel burn
        for u in units:
            if u.strength <= 0:
                continue
            spd = SPEED_KPH[(u.side, u.kind)] * rng.uniform(0.6, 1.1)
            if u.side == "BLUE" and u.x >= OBJECTIVE_X:
                spd = 0.0  # on objective, holding
            base = 90.0 if u.side == "BLUE" else 270.0
            u.heading = (base + rng.uniform(-35, 35)) % 360
            rad = math.radians(u.heading)
            u.x = min(max(u.x + math.sin(rad) * spd * 1000 * dt_h, 0), 99_990)
            u.y = min(max(u.y + math.cos(rad) * spd * 1000 * dt_h, 0), 99_990)
            if u.side == "BLUE":
                u.fuel = max(0.0, u.fuel - spd * dt_h * 0.9 - 0.25)  # %/km + idle burn

        # 2. engagements (one per blue unit per tick)
        for b in blue:
            if b.kind != "mech" or b.strength <= 0:
                continue
            for r in red:
                if r.strength <= 0 or math.dist((b.x, b.y), (r.x, r.y)) > 6_000:
                    continue
                if rng.random() > 0.35:
                    continue
                ev_n += 1
                kills = min(r.strength, rng.choice([0, 1, 1, 2]))
                wia = rng.choice([0, 0, 0, 1, 2])
                spent = round(rng.uniform(8, 20), 1)
                r.strength -= kills
                b.ammo = max(0.0, b.ammo - spent)
                if rng.random() < 0.1:
                    b.strength -= 1
                ev = {"event_id": f"E{ev_n:04d}", "type": "engagement", "t_min": t,
                      "unit_id": b.unit_id, "target_id": r.unit_id, "target_callsign": r.callsign,
                      "target_grid": grid(r.x, r.y), "enemy_destroyed": kills, "friendly_wia": wia,
                      "ammo_expended_pct": spent}
                events.append(ev)
                break

        # 3. resupply: Lifeline 9 tops up the neediest unit every 90 min
        if t and t % 90 == 0:
            needy = sorted((u for u in blue if u.kind == "mech" and u.strength > 0
                            and min(u.fuel, u.ammo) < th.amber), key=lambda u: (min(u.fuel, u.ammo), u.unit_id))
            if needy:
                u = needy[0]
                ev_n += 1
                before = (round(u.fuel, 1), round(u.ammo, 1))
                u.fuel, u.ammo = min(100.0, u.fuel + 60), min(100.0, u.ammo + 50)
                events.append({"event_id": f"E{ev_n:04d}", "type": "resupply", "t_min": t,
                               "unit_id": u.unit_id, "by": "FSC-1-12-L9",
                               "fuel_before": before[0], "ammo_before": before[1]})

        # 4. status + telemetry snapshot (BLUE only: we don't have red telemetry)
        for u in blue:
            new = status_for(u, th, t >= p3_start)
            if new != u.status:
                events.append({"event_id": None, "type": "status_change", "t_min": t,
                               "unit_id": u.unit_id, "from": u.status, "to": new})
                u.status = new
            rec(ts=ts(t), t_min=t, record_type="position", unit_id=u.unit_id, callsign=u.callsign,
                grid=grid(u.x, u.y), heading_deg=round(u.heading), fuel_pct=round(u.fuel, 1),
                ammo_pct=round(u.ammo, 1), strength=u.strength, status=u.status)
        for ev in (e for e in events if e["t_min"] == t and e["type"] != "status_change"):
            ev["rec_id"] = rec(ts=ts(t), t_min=t, record_type=ev["type"],
                               **{k: v for k, v in ev.items() if k not in ("t_min", "type")})["rec_id"]
    return records, events


# --------------------------------------------------------------------------- messy text rendering
def alias(u: Unit, rng: random.Random) -> str:
    n = u.callsign.split()[-1]
    words = {"1": "One", "2": "Two", "3": "Three", "9": "Niner"}
    forms = [u.callsign.upper(), f"{u.callsign[0]}{n}", f"{u.callsign.split()[0]} {words.get(n, n)}", u.callsign]
    if u.kind == "mech":
        forms.append(f"{u.parent} {n}PLT")  # the ONLY alias that disambiguates battalion
    return rng.choice(forms)


def radio_num(n: float, rng: random.Random) -> str:
    n = int(round(n))
    return rng.choice([f"{n}%", f"{n} pct", "-".join(str(n)), f"{n}"])


def stamp(t: int, rng: random.Random) -> str:
    dt = EPOCH + timedelta(minutes=t)
    return rng.choice([dt.strftime("%H%MZ"), dt.strftime("%d%H%MZ%b%y").upper(), dt.strftime("%H:%M")])


def short_grid(g: str, rng: random.Random) -> str:
    _, e, n = g.split()
    return rng.choice([g, f"{e} {n}", f"{e[:3]}{n[:3]}"])  # 8-digit, no zone, or 6-digit (100 m)


def render_comms(units, events, records, duration, rng):
    by_id = {u.unit_id: u for u in units}
    pending = []  # (t, text, ground-truth linkage); msg ids assigned AFTER the chronological sort
    snapshots = {(r["unit_id"], r["t_min"]): r for r in records if r["record_type"] == "position"}

    def emit(t, text, unit_id=None, event_id=None, rec_id=None):
        pending.append((t, f"[{stamp(t, rng)}] {text}",
                        {"t_min": t, "unit_id": unit_id, "event_id": event_id, "rec_id": rec_id}))

    for ev in events:
        u, t = by_id[ev["unit_id"]], ev["t_min"]
        who = alias(u, rng)
        if ev["type"] == "engagement":
            k, w = ev["enemy_destroyed"], ev["friendly_wia"]
            wia = rng.choice([f"req CASEVAC x{w} urgent", f"{w}x WIA cat B"]) if w else rng.choice(["", "no friendly cas", "NFTR"])
            g = short_grid(ev["target_grid"], rng)
            emit(t, rng.choice([
                f"{who}: TIC w/ {ev['target_callsign']} vic {g}. {k}x destroyed. {wia}",
                f"{who} - contact east, {ev['target_callsign'].replace('Red ', 'RED ')} IVO {g}, engaging. BDA {k} kills. {wia}",
                f"{who}: troops in contact!! enemy {ev['target_callsign'].split()[1].lower()} element @ {g} ... BDA {k}. {wia}",
            ]).strip(), u.unit_id, ev["event_id"], ev.get("rec_id"))
        elif ev["type"] == "resupply":
            emit(t, rng.choice([f"LIFELINE 9: complete LOGPAC w/ {who}, topped off CL III/V",
                                f"L9: resupply {who} done, RTB",
                                f"Lifeline Niner - {who} refuel/rearm complete"]), u.unit_id, ev["event_id"], ev.get("rec_id"))
        elif ev["type"] == "status_change" and t > 0:
            r = snapshots[(u.unit_id, t)]
            word = {"GREEN": "green", "AMBER": "amber", "RED": "RED - req resupply ASAP", "BLACK": "BLACK, combat ineffective"}[ev["to"]]
            emit(t, f"{who} LOGSTAT: CL III {radio_num(r['fuel_pct'], rng)} CL V {radio_num(r['ammo_pct'], rng)}, {word}",
                 u.unit_id, None, r["rec_id"])

    # hourly routine LOGSTATs + radio chatter noise
    for t in range(60, duration + 1, 60):
        for u in (x for x in units if x.side == "BLUE"):
            r = snapshots[(u.unit_id, t)]
            if rng.random() < 0.7:  # not every unit reports on time (realism + recall trap)
                emit(t, f"{alias(u, rng)}: logstat fuel {radio_num(r['fuel_pct'], rng)} / ammo {radio_num(r['ammo_pct'], rng)}, "
                        f"{r['status'].lower()}", u.unit_id, None, r["rec_id"])
            if rng.random() < 0.25:
                emit(t, rng.choice([f"{alias(u, rng)}: radio check over", "BLACKJACK 6: lima charlie, out",
                                    f"{alias(u, rng)}: WILCO", "BLACKJACK 6: all stations maintain current posture, out"]), u.unit_id)

    pending.sort(key=lambda m: m[0])  # stable: chronological, emission order within a tick
    lines, msg_map = [], []
    for i, (_, text, meta) in enumerate(pending, 1):
        lines.append(f"#{i:04d} {text}")
        msg_map.append({"msg_id": f"#{i:04d}", **meta})
    return "\n".join(lines) + "\n", msg_map


# --------------------------------------------------------------------------- doctrine
def render_doctrine(units, phases, th, duration) -> dict[str, str]:
    p = {x.num: x for x in phases}
    hhmm = lambda m: (EPOCH + timedelta(minutes=m)).strftime("%H%MZ")
    task_org = "\n".join(f"| {u.unit_id} | {u.callsign} | {u.parent} | {u.kind} |" for u in units if u.side == "BLUE")
    return {
        "opord_iron_lantern.md": f"""# OPORD 31-04 (OPERATION IRON LANTERN) - UNCLASSIFIED // EXERCISE ONLY

## 1. Situation
OPFOR reconnaissance and mechanized elements occupy the GRANITE ridge line (vic {GRID_ZONE} 6200 5000).

## 2. Mission
TF 1-12 attacks east NLT {hhmm(0)} to seize OBJ GRANITE in order to secure the crossing sites.

## 3. Execution
### 3.1 Phasing
| Phase | Name | Start | End |
|---|---|---|---|
""" + "\n".join(f"| {x.num} | {x.name} | {hhmm(x.start_min)} | {hhmm(x.end_min)} |" for x in phases) + f"""

Phases overlap by design: Phase 2 begins at {hhmm(p[2].start_min)} while Phase 1 shaping fires continue.
Phase 3 begins on order at {hhmm(p[3].start_min)} once the breach lanes are proofed.

### 3.2 Task Organization
| Unit ID | Callsign | Parent | Type |
|---|---|---|---|
{task_org}

NOTE: Callsigns are re-used across battalions (e.g. Alpha 1 exists in both 1-12 and 1-21). Always qualify by parent unit.

## 4. Sustainment
See SOP-07 (Logistics Reporting) and SOP-07A (Phase 3 Annex).
""",
        "sop_07_logistics.md": f"""# SOP-07 Logistics Status Reporting

## 7.1 Purpose
Standardizes LOGSTAT reporting of Class III (fuel) and Class V (ammunition).

## 7.2 Reporting Interval
All maneuver platoons submit a LOGSTAT every 60 minutes and immediately on any status change.

## 7.3 Status Thresholds
| Status | Condition |
|---|---|
| GREEN | Class III and Class V at or above {th.amber}% |
| AMBER | Class III or Class V below {th.amber}% |
| RED | Class III or Class V below {th.red}% |
| BLACK | Unit combat ineffective |

A unit reporting RED is prioritized for the next LOGPAC by the Forward Support Company (callsign LIFELINE).

## 7.4 Format
`<CALLSIGN> LOGSTAT: CL III <pct> CL V <pct>, <status>`
""",
        "sop_07a_logistics_annex_p3.md": f"""# SOP-07A Logistics Status Reporting - Phase 3 Annex

## 7A.1 Applicability
This annex amends SOP-07 for the Exploitation phase (Phase 3) only.

## 7A.2 Amended Thresholds
Due to extended lines of communication during exploitation, the RED threshold is raised:
| Status | Condition (Phase 3 only) |
|---|---|
| RED | Class III or Class V below {th.red_p3}% |

All other SOP-07 provisions remain in effect, including the {th.amber}% AMBER threshold.
""",
        "sop_01_roe.md": """# SOP-01 Rules of Engagement (Exercise)

## 1.1 Positive Identification
Engagement requires positive identification (PID) of a hostile force by at least one of: visual confirmation, two independent sensor tracks, or a confirmed hostile act.

## 1.2 Escalation
1. Warn (visual/audible signals).
2. Show of force.
3. Disabling fire.
4. Destructive fire.

## 1.3 Restricted Areas
No indirect fire within 500 m of the crossing sites without TF commander approval.

## 1.4 Reporting
All troops-in-contact (TIC) events are reported immediately using the SALUTE format, followed by battle damage assessment (BDA) within 15 minutes.
""",
        "ttp_breach.md": """# TTP-04 Combined Arms Breach

## 4.1 Fundamentals (SOSRA)
| Step | Action | Lead Element |
|---|---|---|
| Suppress | Fix the enemy overwatching the obstacle | Support-by-fire platoon |
| Obscure | Smoke to degrade enemy observation | Mortars / vehicle smoke |
| Secure | Seize far side of the obstacle | Assault platoon |
| Reduce | Create and proof lanes | Engineer / Sapper element |
| Assault | Pass forces through lanes | Follow-on company |

## 4.2 Lane Marking
Lanes are marked with green (entry) and amber (exit) markers. Lanes are not considered proofed until a mine-roller pass is completed.

## 4.3 Reporting
Report lane status as OPEN, PROOFED, or CLOSED on the command net.
""",
    }


# --------------------------------------------------------------------------- ground truth + traps
def build_ground_truth(units, phases, th, events, records, msg_map, duration):
    by_id = {u.unit_id: u for u in units}
    msg_by_event = {m["event_id"]: m["msg_id"] for m in msg_map if m["event_id"]}
    gt, n = [], 0

    def add(kind, q, answer, sources):
        nonlocal n
        n += 1
        gt.append({"qid": f"GT-{n:04d}", "type": kind, "question": q, "answer": answer, "sources": sources})

    hhmm = lambda m: (EPOCH + timedelta(minutes=m)).strftime("%H%MZ")
    for ev in (e for e in events if e["type"] == "engagement"):
        src = [{"file": "telemetry.jsonl", "rec_id": ev["rec_id"]}]
        if ev["event_id"] in msg_by_event:
            src.append({"file": "comms_log.txt", "msg_id": msg_by_event[ev["event_id"]]})
        add("engagement", f"Which friendly unit engaged {ev['target_callsign']} at {hhmm(ev['t_min'])} and what was the BDA?",
            {"unit_id": ev["unit_id"], "enemy_destroyed": ev["enemy_destroyed"], "friendly_wia": ev["friendly_wia"]}, src)

    first_red = {}
    for r in records:
        if r["record_type"] == "position" and r["status"] == "RED" and r["unit_id"] not in first_red:
            first_red[r["unit_id"]] = r
    for uid, r in sorted(first_red.items()):
        u = by_id[uid]
        doc = "sop_07a_logistics_annex_p3.md" if r["t_min"] >= phases[2].start_min else "sop_07_logistics.md"
        add("threshold_crossing", f"When did {u.callsign} ({u.parent}) first go RED on logistics, and under which SOP threshold?",
            {"ts": r["ts"], "unit_id": uid, "fuel_pct": r["fuel_pct"], "ammo_pct": r["ammo_pct"]},
            [{"file": "telemetry.jsonl", "rec_id": r["rec_id"]}, {"file": f"doctrine/{doc}"}])

    add("doctrine", "What is the Class III RED threshold during Phase 3?", {"value_pct": th.red_p3},
        [{"file": "doctrine/sop_07a_logistics_annex_p3.md"}])
    add("doctrine", "What is the Class III RED threshold during Phase 1?", {"value_pct": th.red},
        [{"file": "doctrine/sop_07_logistics.md"}])
    t_overlap = (phases[1].start_min + phases[0].end_min) // 2
    add("temporal", f"Which phases were active at {hhmm(t_overlap)}?", {"phases": active_phases(phases, t_overlap)},
        [{"file": "doctrine/opord_iron_lantern.md"}])
    return gt


def build_traps(units, phases):
    by_cs: dict[str, list[str]] = {}
    for u in units:
        by_cs.setdefault(u.callsign, []).append(u.unit_id)
    return {
        "callsign_collisions": {cs: ids for cs, ids in sorted(by_cs.items()) if len(ids) > 1},
        "lexical_near_misses": sorted(u.callsign for u in units if u.side == "RED"),
        "phase_overlaps": [{"phases": [a.num, b.num], "start_min": b.start_min, "end_min": a.end_min}
                           for a, b in zip(phases, phases[1:]) if b.start_min < a.end_min],
        "near_duplicate_docs": [["doctrine/sop_07_logistics.md", "doctrine/sop_07a_logistics_annex_p3.md"]],
        "format_variance": ["grids: 8-digit w/ zone, 8-digit w/o zone, 6-digit",
                            "time: HHMMZ, DDHHMMZMONYY (DTG), HH:MM",
                            "numbers: 40%, 40 pct, 4-0, 40",
                            "aliases: ALPHA 1, A1, Alpha One, A/1-12 1PLT"],
        "missing_reports": "~30% of routine hourly LOGSTATs are deliberately omitted",
    }


# --------------------------------------------------------------------------- IO
def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:  # newline="\n": identical bytes on Windows/Linux
        f.write(text)


def jsonl(rows) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--duration", type=int, default=360, help="scenario minutes")
    ap.add_argument("--tick", type=int, default=5, help="telemetry interval, minutes")
    ap.add_argument("--blue", type=int, default=8, help="blue maneuver platoons (+1 logistics unit)")
    ap.add_argument("--red", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    a = ap.parse_args(argv)

    # Independent RNG streams: changing sitrep wording must not change the battle.
    rng_world, rng_sim, rng_text = (random.Random(f"{a.seed}:{s}") for s in ("world", "sim", "text"))
    th = Thresholds(amber=rng_world.choice([45, 50]), red=rng_world.choice([20, 25]), red_p3=rng_world.choice([30, 35]))
    phases = build_phases(a.duration)
    units = build_units(rng_world, a.blue, a.red)

    records, events = simulate(units, phases, th, a.duration, a.tick, rng_sim)
    comms, msg_map = render_comms(units, events, records, a.duration, rng_text)
    docs = render_doctrine(units, phases, th, a.duration)
    gt = build_ground_truth(units, phases, th, events, records, msg_map, a.duration)

    out = a.out
    write(out / "telemetry.jsonl", jsonl(records))
    write(out / "comms_log.txt", comms)
    for name, body in docs.items():
        write(out / "doctrine" / name, body)
    write(out / "ground_truth.jsonl", jsonl(gt))
    write(out / "comms_msg_map.jsonl", jsonl(msg_map))
    write(out / "traps.json", json.dumps(build_traps(units, phases), indent=2, sort_keys=True) + "\n")

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = {"generator_version": GEN_VERSION, "params": {k: str(v) for k, v in vars(a).items() if k != "out"},
                "thresholds": asdict(th),
                "files": {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    manifest["corpus_sha256"] = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
    write(out / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    n_eng = sum(e["type"] == "engagement" for e in events)
    print(f"records={len(records)} engagements={n_eng} comms_lines={len(msg_map)} gt={len(gt)} "
          f"corpus_sha256={manifest['corpus_sha256'][:16]}")


if __name__ == "__main__":
    main()
