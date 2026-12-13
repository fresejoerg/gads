"""Figure kinds for simplified chart mode (approach_docs/046).

A chart is a rendering of a small data object. In simplified mode a recipe step that would
draw a chart instead binds that object in the kernel, in the shape its kind declares, and GADS
renders it: as a table in phase A (`to_table`), as a deterministic chart later. The model's
work, computing the right numbers and saying what they mean, stays the model's; driving a
plotting library does not.

A recipe node opts in with
    figure: {kind: confusion_matrix, data: confusion}
and optionally `simplified_intent` (when the step also does non-plotting work), and
`figure.produces` / `figure.required_metrics` (replacing the node's own in simplified mode;
default: produces = [data], no required metrics).

Each kind: `shape` (the text the model is shown), `validate(data) -> (normalized, error)`,
`to_table(data) -> {headers, rows, notes}`, `to_text(data) -> str` (for prompts).
"""
import json
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

FIGURE_PREFIX = "GADS_FIGURE_JSON:"
MAX_RANKING_ROWS = 30
MAX_DISTRIBUTION_VARS = 60
SKIPPED_KEY = "_skipped"   # {name: reason}: keys deliberately left out (checked by `covers`)
MAX_LABELS = 20
_QKEYS = ("min", "p25", "p50", "p75", "max")


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _fmt(x: Any) -> str:
    """Readable numbers: thousands separators, never scientific notation for ordinary
    magnitudes (a column read "12,285 | 1.176e+05 | 237,642" in run 2c1be036)."""
    if isinstance(x, bool) or x is None:
        return "" if x is None else str(x)
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        a = abs(x)
        if x.is_integer() and a < 1e15:
            return f"{int(x):,}"
        if a >= 1e15 or (0 < a < 1e-4):
            return f"{x:.3e}"
        if a >= 1000:
            return f"{x:,.0f}"
        if a >= 1:
            return f"{x:.4g}"
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return str(x)


# ——— confusion_matrix ———————————————————————————————————————————————————————————————
def _cm_validate(d: Any) -> Tuple[Any, Optional[str]]:
    if not isinstance(d, dict):
        return None, f"expected a dict with 'labels' and 'matrix', got {type(d).__name__}"
    labels, matrix = d.get("labels"), d.get("matrix")
    if not isinstance(labels, list) or not (2 <= len(labels) <= MAX_LABELS):
        return None, f"'labels' must be a list of 2..{MAX_LABELS} class labels"
    n = len(labels)
    if (not isinstance(matrix, list) or len(matrix) != n
            or any(not isinstance(r, list) or len(r) != n for r in matrix)):
        return None, f"'matrix' must be {n}x{n} (rows = actual, columns = predicted, in 'labels' order)"
    rows = []
    for r in matrix:
        row = []
        for v in r:
            f = _num(v)
            if f is None or f < 0 or not float(f).is_integer():
                return None, "'matrix' must hold non-negative integer counts"
            row.append(int(f))
        rows.append(row)
    out = {"labels": [str(x) for x in labels], "matrix": rows}
    if d.get("threshold") is not None:
        t = _num(d.get("threshold"))
        if t is None:
            return None, "'threshold' must be a number when given"
        out["threshold"] = t
    return out, None


def _cm_table(d: Dict[str, Any]) -> Dict[str, Any]:
    labels, m = d["labels"], d["matrix"]
    headers = ["actual \\ predicted"] + labels + ["total"]
    rows = [[lab] + [_fmt(v) for v in r] + [_fmt(sum(r))] for lab, r in zip(labels, m)]
    col_tot = [sum(r[j] for r in m) for j in range(len(labels))]
    total = sum(col_tot)
    rows.append(["total"] + [_fmt(v) for v in col_tot] + [_fmt(total)])
    notes = []
    if d.get("threshold") is not None:
        notes.append(f"decision threshold {d['threshold']:.3g}")
    if total:
        acc = sum(m[i][i] for i in range(len(labels))) / total
        notes.append(f"accuracy {acc:.3f}")
    if len(labels) == 2 and total:
        tn, fp, fn, tp = m[0][0], m[0][1], m[1][0], m[1][1]
        pos = labels[1]
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        notes.append(f"for class `{pos}`: precision {prec:.3f}, recall {rec:.3f} "
                     f"({fp:,} false positives, {fn:,} false negatives)")
    return {"headers": headers, "rows": rows, "notes": notes}


# ——— ranking ————————————————————————————————————————————————————————————————————————
def _rank_validate(d: Any) -> Tuple[Any, Optional[str]]:
    items = d
    if isinstance(d, dict):            # {name: value} is the obvious shorthand; accept it
        items = [{"name": k, "value": v} for k, v in d.items()]
    if not isinstance(items, list) or not items:
        return None, "expected a non-empty list of {'name', 'value'} (or a {name: value} dict)"
    out = []
    for it in items:
        if not isinstance(it, dict) or "name" not in it or "value" not in it:
            return None, "every entry needs 'name' and 'value' (optional 'error')"
        v = _num(it["value"])
        if v is None:
            return None, f"'value' of {it.get('name')!r} is not a finite number"
        e = {"name": str(it["name"]), "value": v}
        if it.get("error") is not None and _num(it.get("error")) is not None:
            e["error"] = _num(it["error"])
        out.append(e)
    out.sort(key=lambda e: -abs(e["value"]))
    return out[:MAX_RANKING_ROWS], None


def _rank_table(d: List[Dict[str, Any]]) -> Dict[str, Any]:
    has_err = any("error" in e for e in d)
    headers = ["#", "name", "value"] + (["± error"] if has_err else [])
    rows = [[str(i), e["name"], _fmt(e["value"])] + ([_fmt(e.get("error"))] if has_err else [])
            for i, e in enumerate(d, 1)]
    return {"headers": headers, "rows": rows, "notes": []}


# ——— distribution ———————————————————————————————————————————————————————————————————
def _dist_validate(d: Any) -> Tuple[Any, Optional[str]]:
    if not isinstance(d, dict) or not d:
        return None, "expected a non-empty dict {column: {n, missing, quantiles | top_values}}"
    d = dict(d)
    skipped = d.pop(SKIPPED_KEY, None) or {}
    if not isinstance(skipped, dict):
        return None, f"'{SKIPPED_KEY}' must be a dict {{column: reason}}"
    if not d:
        return None, "no column summarised"
    out = {}
    for col, s in list(d.items())[:MAX_DISTRIBUTION_VARS]:
        if not isinstance(s, dict):
            return None, f"entry for {col!r} must be a dict"
        n, miss = _num(s.get("n")), _num(s.get("missing", 0))
        if n is None or miss is None:
            return None, f"{col!r} needs numeric 'n' and 'missing'"
        e: Dict[str, Any] = {"n": int(n), "missing": int(miss)}
        q = s.get("quantiles")
        if isinstance(q, dict):
            qq = {k: _num(q.get(k)) for k in _QKEYS}
            if any(v is None for v in qq.values()):
                return None, f"{col!r}: 'quantiles' needs numeric {', '.join(_QKEYS)}"
            e["quantiles"] = qq
        tv = s.get("top_values")
        if isinstance(tv, dict):
            e["top_values"] = {str(k): int(_num(v) or 0) for k, v in list(tv.items())[:8]}
        if "quantiles" not in e and "top_values" not in e:
            return None, f"{col!r} needs 'quantiles' (numeric) or 'top_values' (categorical)"
        out[str(col)] = e
    if skipped:
        out[SKIPPED_KEY] = {str(k): str(v)[:120] for k, v in skipped.items()}
    return out, None


def _dist_table(d: Dict[str, Any]) -> Dict[str, Any]:
    headers = ["column", "n", "missing", "min", "25%", "median", "75%", "max", "most frequent"]
    rows = []
    for col, e in d.items():
        if col == SKIPPED_KEY:
            continue
        q = e.get("quantiles") or {}
        tv = e.get("top_values") or {}
        top = ", ".join(f"{k} ({v:,})" for k, v in list(tv.items())[:4])
        rows.append([col, _fmt(e["n"]), _fmt(e["missing"])]
                    + [_fmt(q.get(k)) if q else "" for k in _QKEYS] + [top])
    skipped = d.get(SKIPPED_KEY) or {}
    notes = ([f"not summarised: " + "; ".join(f"{k} ({v})" for k, v in skipped.items())]
             if skipped else [])
    return {"headers": headers, "rows": rows, "notes": notes}


FIGURE_KINDS: Dict[str, Dict[str, Any]] = {
    "confusion_matrix": {
        "shape": ("a dict {'labels': [<class labels, negative first>], 'matrix': [[counts]] "
                  "(rows = actual, columns = predicted, in 'labels' order), "
                  "'threshold': <number, optional>}"),
        "validate": _cm_validate, "to_table": _cm_table,
    },
    "ranking": {
        "shape": ("a list [{'name': <str>, 'value': <number>, 'error': <number, optional>}], "
                  f"largest first, at most {MAX_RANKING_ROWS} entries"),
        "validate": _rank_validate, "to_table": _rank_table,
    },
    "distribution": {
        "shape": ("a dict {<column>: {'n': <int>, 'missing': <int>, and either 'quantiles': "
                  "{'min','p25','p50','p75','max'} (numeric columns) or 'top_values': "
                  "{<label>: <count>} (categorical, at most 8)}}, "
                  f"at most {MAX_DISTRIBUTION_VARS} columns; columns you deliberately leave out go in "
                  f"'{SKIPPED_KEY}': {{<column>: <reason>}}"),
        "validate": _dist_validate, "to_table": _dist_table,
    },
}


def validate(kind: str, data: Any) -> Tuple[Any, Optional[str]]:
    spec = FIGURE_KINDS.get(kind)
    if spec is None:
        return None, f"unknown figure kind {kind!r}"
    return spec["validate"](data)


def _keys_of(data: Any) -> List[str]:
    if isinstance(data, dict):
        return [str(k) for k in data if k != SKIPPED_KEY]
    if isinstance(data, list):
        return [str(e.get("name")) for e in data if isinstance(e, dict)]
    return []


def coverage_error(data: Any, expected: Any) -> Optional[str]:
    """The step must account for every expected key (a recipe's `figure.covers`): each is
    either in the data or listed in `_skipped` with a reason. Returns the error for the
    Coder, or None. Fail-open on an unusable `expected`. When more keys are expected than a
    table may hold, a full table is accepted."""
    if not isinstance(expected, list) or not expected:
        return None
    have = set(_keys_of(data))
    skipped = set((data.get(SKIPPED_KEY) or {}).keys()) if isinstance(data, dict) else set()
    missing = [str(k) for k in expected if str(k) not in have | skipped]
    if not missing or len(have) >= MAX_DISTRIBUTION_VARS:
        return None
    shown = ", ".join(f"`{m}`" for m in missing[:20]) + (" …" if len(missing) > 20 else "")
    return (f"{len(missing)} of {len(expected)} expected entries are missing: {shown}. Add each, "
            f"or list it in '{SKIPPED_KEY}' as {{name: reason}} if you leave it out on purpose.")


def to_table(kind: str, data: Any) -> Optional[Dict[str, Any]]:
    spec = FIGURE_KINDS.get(kind)
    try:
        return spec["to_table"](data) if spec else None
    except Exception:      # a report must never fail on one table
        return None


def to_text(kind: str, data: Any, max_rows: int = 12) -> str:
    """Compact plain-text rendering for model prompts (Synthesizer, Critique)."""
    t = to_table(kind, data)
    if not t:
        return ""
    lines = [" | ".join(t["headers"])]
    lines += [" | ".join(r) for r in t["rows"][:max_rows]]
    if len(t["rows"]) > max_rows:
        lines.append(f"... ({len(t['rows']) - max_rows} more rows)")
    lines += t["notes"]
    return "\n".join(lines)


def simplified_node(node: Dict[str, Any]) -> Dict[str, Any]:
    """The simplified-mode version of a recipe node that declares `figure`: the model binds
    the chart's data object instead of drawing it. Returns a new dict; the input is unchanged.
    Raises ValueError for an unknown kind (caught by recipe validation)."""
    fig = node.get("figure") or {}
    kind, var = fig.get("kind"), fig.get("data")
    if kind not in FIGURE_KINDS or not var:
        raise ValueError(f"node {node.get('id')!r}: figure needs a known kind and a data name")
    shape = FIGURE_KINDS[kind]["shape"]
    subject = ((node.get("report") or {}).get("title")
               or str(node.get("id", "")).replace("_", " "))
    intent = (node.get("simplified_intent") or "").strip() or (
        f"Compute the numbers behind this step's {kind.replace('_', ' ')} ({subject}) from the "
        f"objects already in the kernel.")
    intent += (
        f"\n\nSIMPLIFIED CHART MODE: do NOT plot, draw or save any figure, and import no "
        f"plotting library. Bind `{var}` as {shape}. GADS renders it in the report. Then call "
        f"gads_emit_insight('{var}', '<one plain-language sentence on what these numbers show>'). "
        f"This step's deliverable is the variable `{var}` in the kernel, not a file: recipe rules "
        f"about saving figures or writing files do not apply to it."
        + (f" Account for EVERY entry: GADS checks `{var}` against the full list and refuses a "
           f"step that silently leaves some out." if fig.get("covers") else ""))
    out = dict(node)
    out["intent"] = intent
    out["produces"] = list(fig.get("produces") or [var])
    if var not in out["produces"]:
        out["produces"].insert(0, var)
    out["required_metrics"] = list(fig.get("required_metrics") or [])
    # The recipe's postconditions test the figure outputs this mode drops.
    out["postconditions"] = list(fig.get("postconditions") or [])
    out["attached_skills"] = []          # declared skill-free: no visualization guidance
    out["chart_mode"] = "simplified"
    return out


FIGURE_ERROR_PREFIX = "GADS_FIGURE_ERROR:"


def probe_code(var: str) -> str:
    """Kernel code that prints the data object as one GADS_FIGURE_JSON line. numpy / pandas
    values are unboxed and dict keys made strings (np.unique and value_counts give numpy or
    Timestamp keys, which json refuses); anything else that fails prints GADS_FIGURE_ERROR
    with the reason, so the step is told why rather than that the name is unbound."""
    return f"""
import json as _jf
def _gads_fig_conv(o, _d=0):
    if _d > 6:
        return str(o)
    try:
        import numpy as _npf, pandas as _pdf
        if isinstance(o, _pdf.DataFrame):
            o = o.to_dict(orient="records")
        elif isinstance(o, _pdf.Series):
            o = o.to_dict()
        elif isinstance(o, _npf.ndarray):
            o = o.tolist()
        elif isinstance(o, _npf.generic):
            o = o.item()
    except ImportError:
        pass
    if isinstance(o, dict):
        return {{str(k): _gads_fig_conv(v, _d + 1) for k, v in o.items()}}
    if isinstance(o, (list, tuple, set)):
        return [_gads_fig_conv(v, _d + 1) for v in o]
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    return str(o)
try:
    _gads_fig_s = _jf.dumps(_gads_fig_conv({var}))
    print("{FIGURE_PREFIX}" + (_gads_fig_s if len(_gads_fig_s) <= 200000 else "null"))
except NameError:
    print("{FIGURE_PREFIX}null")
except Exception as _gads_fig_e:
    print("{FIGURE_ERROR_PREFIX}" + type(_gads_fig_e).__name__ + ": " + str(_gads_fig_e)[:300])
for _gads_fig_n in ("_gads_fig_s", "_gads_fig_conv", "_gads_fig_e", "_jf"):
    globals().pop(_gads_fig_n, None)
globals().pop("_gads_fig_n", None)
"""


def probe_error(stdout: str) -> Optional[str]:
    """The serialisation error the probe reported, if any."""
    if stdout and FIGURE_ERROR_PREFIX in stdout:
        return stdout.split(FIGURE_ERROR_PREFIX, 1)[1].strip().split("\n")[0]
    return None


def parse_probe(stdout: str) -> Tuple[bool, Any]:
    """(found, value) from probe output."""
    if not stdout or FIGURE_PREFIX not in stdout:
        return False, None
    raw = stdout.split(FIGURE_PREFIX, 1)[1].strip().split("\n")[0]
    try:
        return True, json.loads(raw)
    except Exception:
        return False, None
