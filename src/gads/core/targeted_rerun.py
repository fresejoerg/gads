"""Targeted rerun after a completeness gap on a deterministic recipe plan.

A CompletenessVerifier gap sends the workflow back for another attempt. On a recipe plan the
kernel is kept and resume skips every node whose outputs are still live, so a node that
"completed" without doing its job (run 2c1be036: `n_bivariate_figures = 0`) was skipped again
and both replans re-ran nothing. Here the deficient nodes are picked from evidence, and they and
everything downstream of them run again, the gap fed to the Coder as the first-attempt error.

Selection, in order of trust:
  1. a recipe `postconditions` expression that evaluates False in the kernel (one probe; an
     expression that raises, e.g. names a variable the node never bound, is no evidence);
  2. a node id, or a variable the node produces, named in the verifier's gap text (names with
     an underscore only: "df" or "model" would match anything).
No node identified -> no replan: rerunning nothing cannot close the gap.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

PROBE_PREFIX = "GADS_POSTCOND_JSON:"


def postcondition_probe_code(nodes: Dict[str, Dict[str, Any]]) -> str:
    """Kernel code that evaluates every node's postconditions and prints, as one line, the
    expressions that evaluated False: {node_id: [expr, ...]}. Raising ones are left out."""
    checks = {nid: list(n.get("postconditions") or []) for nid, n in nodes.items()
              if n.get("postconditions")}
    return f"""
import json as _gpj
_gads_pc_failed = {{}}
for _gads_pc_node, _gads_pc_exprs in {json.dumps(checks)}.items():
    for _gads_pc_e in _gads_pc_exprs:
        try:
            if not eval(_gads_pc_e, globals()):
                _gads_pc_failed.setdefault(_gads_pc_node, []).append(_gads_pc_e)
        except Exception:
            pass
print("{PROBE_PREFIX}" + _gpj.dumps(_gads_pc_failed))
for _gads_pc_n in ("_gads_pc_failed", "_gads_pc_node", "_gads_pc_exprs", "_gads_pc_e", "_gpj"):
    globals().pop(_gads_pc_n, None)
globals().pop("_gads_pc_n", None)
"""


def parse_postcondition_probe(stdout: str) -> Dict[str, List[str]]:
    if not stdout or PROBE_PREFIX not in stdout:
        return {}
    raw = stdout.split(PROBE_PREFIX, 1)[1].strip().split("\n")[0]
    try:
        d = json.loads(raw)
    except ValueError:
        return {}
    return {str(k): [str(e) for e in v] for k, v in d.items() if isinstance(v, list)} \
        if isinstance(d, dict) else {}


def _mentioned(name: str, text: str) -> bool:
    return "_" in name and re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", text) is not None


def descendants(nodes: Dict[str, Dict[str, Any]], roots: Iterable[str]) -> Set[str]:
    """`roots` plus every node that depends on one of them, transitively."""
    out = set(roots)
    changed = True
    while changed:
        changed = False
        for nid, n in nodes.items():
            if nid not in out and any(d in out for d in (n.get("depends_on") or [])):
                out.add(nid)
                changed = True
    return out


def select_rerun_nodes(nodes: Dict[str, Dict[str, Any]], failed_postconditions: Dict[str, List[str]],
                       gap_text: str) -> Tuple[Set[str], Dict[str, str]]:
    """(nodes to rerun incl. descendants, {node_id: feedback for its Coder}). Empty when no
    node can be tied to the gap."""
    reasons: Dict[str, str] = {}
    for nid, exprs in failed_postconditions.items():
        if nid in nodes and exprs:
            reasons[nid] = ("its success criteria did not hold: "
                            + "; ".join(f"`{e}` is False" for e in exprs))
    text = gap_text or ""
    for nid, n in nodes.items():
        if nid in reasons:
            continue
        named = [v for v in [nid, *(n.get("produces") or [])] if _mentioned(str(v), text)]
        if named:
            reasons[nid] = "the completeness check named " + ", ".join(f"`{v}`" for v in named)
    if not reasons:
        return set(), {}
    gap = text.strip()[:800]
    feedback = {}
    for nid, why in reasons.items():
        feedback[nid] = (f"This step completed in the previous attempt, but {why}. "
                         f"Completeness check: {gap}\nRedo the step so that it actually "
                         f"delivers what its description asks for.")
    rerun = descendants(nodes, reasons)
    for nid in rerun - set(reasons):
        feedback[nid] = ("An upstream step is being redone; recompute this step from its "
                         "current inputs.")
    return rerun, feedback


def dag_view(dag_nodes: Optional[List[Any]]) -> Dict[str, Dict[str, Any]]:
    """{id: {depends_on, produces, postconditions}} from ReconciliationReport nodes."""
    out: Dict[str, Dict[str, Any]] = {}
    for n in dag_nodes or []:
        g = n.get if isinstance(n, dict) else (lambda k, _n=n: getattr(_n, k, None))
        if g("id"):
            out[str(g("id"))] = {"depends_on": list(g("depends_on") or []),
                                 "produces": list(g("produces") or []),
                                 "postconditions": list(g("postconditions") or [])}
    return out
