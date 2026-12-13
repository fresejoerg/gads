"""Look before retrying: what the names on the failing line actually hold.

A structure error (KeyError, AttributeError, TypeError, IndexError, a shape/length
ValueError) means the step's code assumed the wrong shape for an object. The retry was told
the message, the failing line and what the attempt printed, but not what the object is, so
it guessed again (run e926347b: `viz["summary"]` was a DataFrame, attempt 1 called
`.values()` on it as if it were a dict of dicts, attempt 2 iterated it and got column
names). Pinterest's Dash found the same for SQL: blind retries followed schema errors 94%
of the time, fixed by a mandatory schema lookup before the retry.

So, after such a failure, one kernel probe describes the variables the failing line reads
(and constant subscripts of them, `viz["summary"]`): type, shape, columns with dtypes, keys,
a few rows. Variables bound before the error are still in the kernel. Locals of a function
the step defined are not, and are skipped. The probe never calls attributes or methods,
only plain indexing of dicts, lists, tuples and pandas objects.
"""
from __future__ import annotations

import ast
import builtins
import json
import re
from typing import Iterable, List

PROBE_PREFIX = "GADS_VARPROBE_JSON:"
MAX_TARGETS = 4
DESC_CHARS = 350
NOTE_CHARS = 900

STRUCTURE_ERRORS = {"KeyError", "AttributeError", "TypeError", "IndexError"}
# A ValueError is a structure error only when it is about shape/labels, not a bad value.
_VALUE_STRUCTURE = re.compile(
    r"shape|length|dimension|columns|not in index|cannot reshape|broadcast|must match|"
    r"inconsistent numbers of samples|Expected 2D|could not convert string",
    re.IGNORECASE)

# Common module aliases: never worth a probe slot.
_SKIP_NAMES = {"pd", "np", "plt", "sns", "json", "os", "re", "math", "sp", "stats", "sm",
               "px", "go", "mpl", "Path", "self"}
_BUILTINS = set(dir(builtins))


def is_structure_error(ename: str, evalue: str = "") -> bool:
    if ename in STRUCTURE_ERRORS:
        return True
    return ename == "ValueError" and bool(_VALUE_STRUCTURE.search(str(evalue or "")))


def _parse(line: str):
    s = line.strip()
    for cand in (s, s + " pass", s.rstrip(":").rstrip(), s.rstrip(",").rstrip()):
        try:
            return ast.parse(cand)
        except SyntaxError:
            continue
    return None


def _const_chain(node) -> bool:
    """`name[...]...` with only str/int constant keys, at most 3 deep."""
    depth = 0
    while isinstance(node, ast.Subscript):
        sl = node.slice
        if not (isinstance(sl, ast.Constant) and isinstance(sl.value, (str, int))
                and not isinstance(sl.value, bool)):
            return False
        node = node.value
        depth += 1
        if depth > 3:
            return False
    return isinstance(node, ast.Name)


def probe_targets(lines: Iterable[str]) -> List[str]:
    """Expressions worth describing, from the failing line(s): the names the line reads
    (not ones it binds, so comprehension and loop variables are left out) and constant
    subscript chains of them. Most specific first, capped at MAX_TARGETS."""
    chains: List[str] = []
    names: List[str] = []
    for line in lines or []:
        tree = _parse(str(line))
        if tree is None:
            continue
        bound = {n.id for n in ast.walk(tree)
                 if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
        bound |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.Lambda)
                  for a in n.args.args}
        nodes = sorted((n for n in ast.walk(tree) if hasattr(n, "col_offset")),
                       key=lambda n: (n.lineno, n.col_offset))
        for n in nodes:
            if isinstance(n, ast.Subscript) and _const_chain(n):
                base = n
                while isinstance(base, ast.Subscript):
                    base = base.value
                if base.id in bound or base.id in _SKIP_NAMES:
                    continue
                expr = ast.unparse(n)
                # Keep the longest chain only (viz["a"]["b"] over viz["a"]).
                if any(c.startswith(expr) for c in chains):
                    continue
                chains = [c for c in chains if not expr.startswith(c)] + [expr]
            elif (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                  and n.id not in bound and n.id not in _BUILTINS
                  and n.id not in _SKIP_NAMES and not n.id.startswith("gads_")):
                if n.id not in names:
                    names.append(n.id)
    out = chains + [n for n in names if n not in chains]
    return out[:MAX_TARGETS]


_PROBE_BODY = r'''
def _gads_varprobe(_exprs):
    import json as _j
    def _cut(s, n):
        s = str(s)
        return s if len(s) <= n else s[:n] + "…"
    def _resolve(expr):
        import ast as _a
        node = _a.parse(expr, mode="eval").body
        keys = []
        while isinstance(node, _a.Subscript):
            keys.append(node.slice.value)
            node = node.value
        g = globals()
        if node.id not in g:
            raise LookupError("unbound")
        v = g[node.id]
        for k in reversed(keys):
            mod = type(v).__module__ or ""
            if isinstance(v, (dict, list, tuple)) or mod.startswith("pandas"):
                v = v[k]
            else:
                raise LookupError("not indexable")
        return v
    def _describe(v):
        import types as _t
        if isinstance(v, (_t.ModuleType, type)) or callable(v) and not hasattr(v, "shape"):
            return None
        try:
            import pandas as _pd
        except Exception:
            _pd = None
        if _pd is not None and isinstance(v, _pd.DataFrame):
            cols = ", ".join(f"{c!r}:{t}" for c, t in list(v.dtypes.items())[:20])
            more = f" (+{v.shape[1] - 20} more)" if v.shape[1] > 20 else ""
            idx = f"{type(v.index).__name__} {list(v.index[:4])}"
            head = v.head(3).to_string(max_cols=8, max_colwidth=18)
            return (f"DataFrame shape={v.shape}; columns: {cols}{more}; index: {_cut(idx, 80)}"
                    f"\n{head}")
        if _pd is not None and isinstance(v, _pd.Series):
            return (f"Series len={len(v)} dtype={v.dtype} name={v.name!r}; "
                    f"index: {_cut(list(v.index[:5]), 80)}; head: {_cut(list(v.head(5)), 120)}")
        if isinstance(v, dict):
            items = ", ".join(f"{k!r}: {type(x).__name__}" for k, x in list(v.items())[:12])
            more = f" (+{len(v) - 12} more)" if len(v) > 12 else ""
            return f"dict with {len(v)} keys: {items}{more}"
        if isinstance(v, (list, tuple, set)):
            seq = list(v)[:20]
            kinds = sorted({type(x).__name__ for x in seq})
            first = f"; first: {_cut(repr(seq[0]), 100)}" if seq else ""
            return f"{type(v).__name__} len={len(v)} of {'/'.join(kinds) or '-'}{first}"
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            return f"{type(v).__name__} shape={v.shape} dtype={v.dtype}"
        return f"{type(v).__name__}: {_cut(repr(v), 120)}"
    out = {}
    for e in _exprs:
        try:
            d = _describe(_resolve(e))
        except Exception:
            continue
        if d:
            out[e] = _cut(d, __CHARS__)
    print("__PREFIX__" + _j.dumps(out))
try:
    _gads_varprobe(__EXPRS__)
finally:
    del _gads_varprobe
'''


def probe_code(exprs: List[str]) -> str:
    return (_PROBE_BODY.replace("__PREFIX__", PROBE_PREFIX)
            .replace("__CHARS__", str(DESC_CHARS))
            .replace("__EXPRS__", repr(list(exprs))))


def parse_probe(stdout) -> dict:
    for ln in str(stdout or "").splitlines():
        if ln.startswith(PROBE_PREFIX):
            try:
                data = json.loads(ln[len(PROBE_PREFIX):])
                return data if isinstance(data, dict) else {}
            except ValueError:
                return {}
    return {}


def probe_note(described: dict) -> str:
    """The block appended to the latest attempt's feedback; empty when nothing resolved."""
    if not described:
        return ""
    parts = []
    for expr, desc in described.items():
        lines = str(desc).split("\n")
        parts.append(f"      {expr} = {lines[0]}"
                     + "".join("\n        " + ln for ln in lines[1:]))
    body = "\n".join(parts)
    if len(body) > NOTE_CHARS:
        body = body[:NOTE_CHARS] + "…"
    return ("\n    WHAT THE FAILING LINE'S VARIABLES HOLD NOW (check this before rewriting):\n"
            + body)
