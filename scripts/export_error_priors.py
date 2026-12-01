"""Build the hosted error-ledger seed, src/gads/knowledge/error_priors.jsonl (032 §10).

A hosted run's "COMMON PITFALLS" prior reads only this curated, read-only snapshot plus its
owner's own events (core/error_ledger.py). It is built from the research ledger:

  - only error events that common_pitfalls would show (same filters, a cluster of
    recipe x node x reason seen at least MIN_COUNT times);
  - one row per cluster with its count, one sample message and the remedy;
  - no model, timestamps or versions; absolute paths replaced with <path>.

The research ledger comes from my own runs on public datasets. Re-run after a batch of
research runs and commit the result with the code (it ships in the image).

    PYTHONPATH=src uv run python scripts/export_error_priors.py [--min-count 2] [--check]
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, "src")
os.environ.setdefault("GADS_DATABASE_URL", "postgresql://unused/unused")

from gads.core import error_ledger  # noqa: E402

_PATH = re.compile(r"(?:/home|/Users|/mnt|/tmp|[A-Za-z]:\\\\)[^\s'\"),]*")


def scrub(text: str) -> str:
    return _PATH.sub("<path>", text or "")


def build(min_count: int) -> list:
    events = error_ledger._load([error_ledger.LEDGER_PATH])
    counts: Counter = Counter()
    first: dict = {}
    for e in events:
        if e.get("type") != "error" or not e.get("recipe_id"):
            continue
        r = e.get("reason") or ""
        if any(p in r.lower() for p in error_ledger._NON_EXECUTING_REASON_PATTERNS):
            continue
        key = (e["recipe_id"], e.get("node"), r)
        counts[key] += 1
        f = first.setdefault(key, {"message": e.get("message", ""), "fix": e.get("fix")})
        if not f.get("fix") and e.get("fix"):
            f["fix"] = e["fix"]
    rows = []
    for (rid, node, reason), c in sorted(counts.items()):
        if c < min_count:
            continue
        f = first[(rid, node, reason)]
        rows.append({"type": "error", "recipe_id": rid, "node": node, "reason": scrub(reason),
                     "message": scrub(f["message"])[:300], "fix": f.get("fix"), "count": c})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--check", action="store_true", help="fail if the committed seed is stale")
    a = ap.parse_args()
    rows = build(a.min_count)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    out = os.path.normpath(error_ledger.SEED_PATH)
    if a.check:
        cur = open(out).read() if os.path.exists(out) else ""
        print("seed up to date" if cur == text else "seed is STALE: re-run without --check")
        sys.exit(0 if cur == text else 1)
    with open(out, "w") as f:
        f.write(text)
    print(f"{len(rows)} pitfall clusters ({sum(r['count'] for r in rows)} events) -> {out}")


if __name__ == "__main__":
    main()
