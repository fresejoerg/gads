#!/usr/bin/env python3
"""Aggregate final-Critique findings across runs (approach_docs/040 phase 3). No LLM, no DB.

    PYTHONPATH=src uv run python scripts/critique_report.py [--min-runs 3] [--backfill-capture] [--json]

Reads `research/critique_ledger.jsonl` (one row per verdict) and prints:
  1. Clusters: findings grouped by (recipe_id, section, category), with distinct runs, specs,
     critique models and execution engines.
  2. Promotion candidates: clusters that recur in >= --min-runs runs AND span >= 2 execution
     engines (execution models, local_model resolved to its weights). A cluster confined to one
     engine is "single engine": most likely model capability, the measurement (approach_docs/019),
     so never an automatic candidate; a human decides.
  3. Critic calibration against the code-only scorecard (research/evals/<pid>.json), joined
     by project_id (the scorecard is written after the ledger row).

--backfill-capture adds the pre-ledger free-text verdicts from the distillation capture
(research/finetune/capture/calls-*.jsonl) as category "unclassified", for calibration only.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gads.core import critique_ledger  # noqa: E402

EVALS_DIR = "research/evals"
CAPTURE_GLOB = "research/finetune/capture/calls-*.jsonl"


def backfill_rows(pattern: str = CAPTURE_GLOB) -> List[Dict[str, Any]]:
    """Policy-1 verdicts from the capture: free text, the model's own approval flag."""
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("stage_name") != "Critique" or not r.get("project_id"):
                    continue
                out = r.get("output") or {}
                if not isinstance(out, dict) or "is_approved" not in out:
                    continue
                if "findings" in out:  # policy 2: the ledger has it already
                    continue
                text = (out.get("critique_feedback") or "").strip()
                substantive = text and not text.lower().startswith(("looks good", "approved"))
                rows.append({
                    "ts": r.get("ts"), "project_id": r["project_id"], "task_id": r.get("task_id"),
                    "spec": r.get("spec"),
                    "recipe_id": r.get("recipe_id"), "critique_model": r.get("model"),
                    "exec_models": [], "engine_id": r.get("engine_id"),
                    "critique_policy": 1, "approved": bool(out.get("is_approved")),
                    "redundant_artifacts": out.get("redundant_artifacts") or [],
                    "findings": ([{"severity": "blocker" if "BLOCKER" in text else "warning",
                                   "category": "unclassified", "section": None,
                                   "finding": text[:300]}] if substantive else []),
                    "backfill": True,
                })
    return rows


def _engine(row: Dict[str, Any]) -> str:
    """What executed the nodes: the execution models, with `local_model` resolved to the
    weights that served it (engine_id). engine_id alone names only the local weights and
    would blur cloud and local runs together."""
    models = row.get("exec_models") or []
    eid = row.get("engine_id")
    if not models:
        return "?"
    return ",".join(sorted({(f"local_model:{eid}" if m == "local_model" and eid else m) for m in models}))


def clusters(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        for f in row.get("findings") or []:
            key = (row.get("recipe_id") or "-", f.get("section") or "-", f.get("category") or "other")
            g = groups.setdefault(key, {"recipe_id": key[0], "section": key[1], "category": key[2],
                                        "runs": set(), "specs": set(), "critics": set(),
                                        "engines": set(), "severities": defaultdict(int),
                                        "examples": []})
            g["runs"].add(row.get("project_id"))
            g["specs"].add(row.get("spec") or "?")
            g["critics"].add(row.get("critique_model") or "?")
            g["engines"].add(_engine(row))
            g["severities"][f.get("severity") or "?"] += 1
            if len(g["examples"]) < 3:
                g["examples"].append(f"{(row.get('project_id') or '')[:8]}: {f.get('finding')}")
    out = []
    for g in groups.values():
        out.append({**g, "runs": sorted(g["runs"]), "specs": sorted(g["specs"]),
                    "critics": sorted(g["critics"]), "engines": sorted(g["engines"]),
                    "severities": dict(g["severities"])})
    return sorted(out, key=lambda g: (-len(g["runs"]), g["recipe_id"], g["section"]))


def classify(cluster: Dict[str, Any], min_runs: int) -> str:
    if cluster["category"] == "unclassified":
        return "unclassified"
    if len(cluster["runs"]) < min_runs:
        return "below threshold"
    # Confined to one engine: the measurement (approach_docs/019), never a harness change,
    # however many specs it spans.
    if len(cluster["engines"]) == 1:
        return "single engine"
    return "CANDIDATE"


def _scorecard_verdict(pid: str, evals_dir: str) -> Optional[str]:
    p = os.path.join(evals_dir, f"{pid}.json")
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            return json.load(f).get("verdict")
    except Exception:
        return None


def calibration(rows: Iterable[Dict[str, Any]], evals_dir: str = EVALS_DIR) -> Dict[str, Any]:
    """Latest verdict per project vs the code-only scorecard verdict."""
    latest: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        pid = r.get("project_id")
        if pid and (pid not in latest or (r.get("ts") or 0) >= (latest[pid].get("ts") or 0)):
            latest[pid] = r
    table = defaultdict(int)
    flagged = {"rejected_on_pass": [], "approved_on_fail": []}
    for pid, r in latest.items():
        sv = _scorecard_verdict(pid, evals_dir) or "unscored"
        approved = r.get("approved")
        cv = "approved" if approved else "no verdict" if approved is None else "rejected"
        table[(cv, sv)] += 1
        if cv == "rejected" and sv == "pass":
            flagged["rejected_on_pass"].append(pid)
        if cv == "approved" and sv == "fail" and r.get("critique_policy", 1) >= 2:
            flagged["approved_on_fail"].append(pid)
    clean = [r for r in latest.values() if not r.get("run_failed") and r.get("critique_policy", 1) >= 2]
    blocker_rate = (sum(any(f.get("severity") == "blocker" for f in r.get("findings") or []) for r in clean)
                    / len(clean)) if clean else None
    return {"table": {f"{k[0]} / scorecard {k[1]}": v for k, v in sorted(table.items())},
            "flagged": flagged, "blocker_rate_on_code_clean_runs": blocker_rate,
            "projects": len(latest)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ledger", default=critique_ledger.LEDGER_PATH)
    ap.add_argument("--evals", default=EVALS_DIR)
    ap.add_argument("--min-runs", type=int, default=3)
    ap.add_argument("--backfill-capture", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    rows = critique_ledger.read(a.ledger)
    n_ledger = len(rows)
    if a.backfill_capture:
        seen = {r.get("task_id") for r in rows}
        rows += [r for r in backfill_rows() if r.get("task_id") not in seen]
    cl = clusters(rows)
    for c in cl:
        c["class"] = classify(c, a.min_runs)
    cal = calibration(rows, a.evals)

    if a.json:
        print(json.dumps({"rows": len(rows), "ledger_rows": n_ledger, "clusters": cl,
                          "calibration": cal}, indent=2, default=str))
        return 0

    print(f"Critique ledger: {n_ledger} verdict(s)"
          + (f" + {len(rows) - n_ledger} backfilled" if a.backfill_capture else "")
          + f", {cal['projects']} project(s)\n")
    print(f"== Clusters (min runs for a candidate: {a.min_runs}) ==")
    if not cl:
        print("  (no findings)")
    for c in cl:
        sev = ", ".join(f"{k} {v}" for k, v in sorted(c["severities"].items()))
        print(f"  [{c['class']}] {c['recipe_id']} / {c['section']} / {c['category']}: "
              f"{len(c['runs'])} run(s), {len(c['specs'])} spec(s), {len(c['engines'])} engine(s); {sev}")
        for ex in c["examples"]:
            print(f"      - {ex[:160]}")
    print("\n== Critic calibration (latest verdict per project vs code-only scorecard) ==")
    for k, v in cal["table"].items():
        print(f"  {k}: {v}")
    br = cal["blocker_rate_on_code_clean_runs"]
    print(f"  blocker rate on runs clean by code (policy 2): {'n/a' if br is None else f'{br:.0%}'}")
    for k, pids in cal["flagged"].items():
        if pids:
            print(f"  {k}: {', '.join(p[:8] for p in pids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
