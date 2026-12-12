"""Infeasibility: the run stops because the data cannot satisfy the request (approach_docs/045).

A native that finds the request impossible on this data (a binary task on a 3-class target)
raises an exception named `GadsInfeasible` carrying a `gads_infeasible` record. The native
tracing wrapper (`gads.knowledge.native.traced`) prints that record as one
`GADS_INFEASIBLE:{json}` line, tagged with the native's name as `source`. The executor reads it
here, stops the step (no retry, no fallback, no error-ledger entry) and the workflow stops the
run without a replan and reports it with the statement built by `format_statement`.

Trust: only a record printed by the wrapper, i.e. raised inside a registered native, counts.
Model code that raises an exception of that name itself produces no record and fails as usual.

Record fields (all JSON): code, kind (`needs_decision` | `impossible`), headline, asked,
evidence (dict), why, options (list of str), source (the native, set by the wrapper).
"""
import json
from typing import Any, Dict, Iterable, Optional, Tuple

PREFIX = "GADS_INFEASIBLE:"
ENAME = "GadsInfeasible"
NARRATIVE_PREFIX = "[INFEASIBLE]"
KINDS = ("needs_decision", "impossible")


# Decisions a user can hand a launch (approach_docs/045 §8): the answer to a `needs_decision`
# stop. They win over the spec, are written into the stage's workflow_spec.md and bound in the
# kernel, so they hold whether or not a model writes the call.
DECISION_KEYS = ("target_classes",)


def validate_decisions(decisions: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The accepted decisions, or ValueError naming what is wrong."""
    out: Dict[str, Any] = {}
    for k, v in (decisions or {}).items():
        if k not in DECISION_KEYS:
            raise ValueError(f"unknown decision {k!r}; known: {', '.join(DECISION_KEYS)}")
        if k == "target_classes":
            if (not isinstance(v, list) or len(v) < 2
                    or not all(isinstance(x, (str, int, float)) and not isinstance(x, bool) for x in v)):
                raise ValueError("target_classes must be a list of at least 2 labels (numbers or strings)")
        out[k] = v
    return out


def extract(stdout: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Strip GADS_INFEASIBLE lines from stdout. Returns (clean stdout, last record or None)."""
    if not stdout or PREFIX not in stdout:
        return stdout, None
    keep, rec = [], None
    for line in stdout.split("\n"):
        i = line.find(PREFIX)
        if i < 0:
            keep.append(line)
            continue
        try:
            parsed = json.loads(line[i + len(PREFIX):])
            if isinstance(parsed, dict):
                rec = parsed
            if line[:i].strip():
                keep.append(line[:i])
        except Exception:
            keep.append(line)
    return "\n".join(keep), rec


def confirmed(error: Optional[Dict[str, Any]], rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The record, if this execution really ended on it: the run raised `GadsInfeasible` and a
    native's wrapper reported it. A record whose exception the code caught and survived is no
    stop (the code dealt with it); an error of that name without a record was not raised by a
    native and is an ordinary failure."""
    if not error or not isinstance(rec, dict) or error.get("ename") != ENAME:
        return None
    if not rec.get("source") or not rec.get("code"):
        return None
    out = dict(rec)
    if out.get("kind") not in KINDS:
        out["kind"] = "impossible"
    return out


def _fmt_value(v: Any) -> str:
    if isinstance(v, dict):
        return " · ".join(f"`{k}` {_fmt_value(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt_value(x) for x in v)
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


def headline(rec: Dict[str, Any]) -> str:
    return (rec.get("headline") or rec.get("code") or "the request cannot be met on this data").rstrip(".")


def format_statement(rec: Dict[str, Any], markdown: bool = True) -> str:
    """The fixed statement shown to the user. Built from the record only, never by a model,
    so it always says exactly what the check found."""
    b = (lambda s: f"**{s}**") if markdown else (lambda s: s)
    lines = [b(f"This run stopped: {headline(rec)}.")]
    if rec.get("asked"):
        lines.append(f"{b('Asked:')} {rec['asked']}")
    ev = rec.get("evidence") or {}
    if ev:
        lines.append(f"{b('The data:')} " + "; ".join(f"{k}: {_fmt_value(v)}" for k, v in ev.items()))
    if rec.get("why"):
        lines.append(f"{b('Why that blocks it:')} {rec['why']}")
    opts = [o for o in (rec.get("options") or []) if o]
    if opts:
        lines.append(b("Ways forward:"))
        lines += [f"{i}. {o}" for i, o in enumerate(opts, 1)]
    what = "needs your decision" if rec.get("kind") == "needs_decision" else "not possible on this data"
    src = f"`{rec.get('source', '?')}`" if markdown else rec.get("source", "?")
    tail = f"Detected by {src} ({rec.get('code')}; {what})."
    lines.append(f"_{tail}_" if markdown else tail)
    return "\n".join(lines)


def narrative(rec: Dict[str, Any], synth_narrative: Optional[str]) -> str:
    """Project narrative: the marker and headline first (outcome readers key on the prefix),
    then the Synthesizer's text."""
    head = f"{NARRATIVE_PREFIX} {headline(rec)}."
    return head + ("\n\n" + synth_narrative if synth_narrative else "")


def from_tasks(tasks: Iterable[Any]) -> Optional[Dict[str, Any]]:
    """The infeasibility record of a run, from its tasks (latest failed task carrying one), so
    the report and `rebuild_dashboard` find it from the DB alone."""
    found = None
    for t in tasks:
        rec = (getattr(t, "result_json", None) or {}).get("infeasible")
        if getattr(t, "status", None) == "failed" and isinstance(rec, dict):
            if found is None or (getattr(t, "created_at", None) and getattr(found[0], "created_at", None)
                                 and t.created_at > found[0].created_at):
                found = (t, rec)
    return found[1] if found else None
