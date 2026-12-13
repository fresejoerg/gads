"""Regression: gads_feature_importance(use_shap=True) computes SHAP and returns it.

Before, use_shap=True ran TreeExplainer on 500 rows and threw the values away (only a
`shap_available` flag came back). Now: tree models via TreeExplainer, everything else
(pipelines with categorical columns, linear models) via the model-agnostic permutation
explainer; mean |SHAP| sits next to permutation importance with a rank agreement; a SHAP
failure never fails the call. Runs the native's source in the live local sandbox (the
sandbox's pinned shap), on synthetic data where one feature carries the signal.

    PYTHONPATH=src uv run python scripts/test_feature_importance_shap.py
"""
import inspect
import json
import os
import sys
import time
import uuid

import httpx

from gads.knowledge.native.model_selection import gads_feature_importance

URL = os.environ.get("GADS_SANDBOX_URL", "http://localhost:8000").rstrip("/")
failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


print("0. skill reach (offline): who gets model_explainability")
import contextlib, io
from gads.core.knowledge import KnowledgeRegistry
with contextlib.redirect_stdout(io.StringIO()):
    reg = KnowledgeRegistry("src/gads/knowledge/recipes")
# Execution adds a keyword skill to a curated node at >= 2 hits (server.py KEYWORD_HIT_THRESHOLD).
leaks = [f"{rid}:{n.id}" for rid, r in reg.recipes.items() for n in r.dag
         if any(s.startswith("autogluon") for s in (n.attached_skills or []))
         and dict((sk.id, h) for sk, h in reg.find_skills_scored(n.intent)).get("model_explainability", 0) >= 2]
check("no AutoGluon-pinned recipe step gets the skill (its native does not fit a TabularPredictor)",
      not leaks, leaks)
for desc in ("Compute SHAP values for the tuned model", "Explain the predictions for the top churners",
             "Identify the key drivers of attrition", "Rank feature importance on the holdout"):
    check(f"matches: {desc!r}", "model_explainability" in [sk.id for sk in reg.find_skills(desc)])
check("does not match a fruit dataset", "model_explainability" not in
      [sk.id for sk in reg.find_skills("Load the lime and lemon sales data")])

try:
    httpx.get(f"{URL}/health", timeout=5).raise_for_status()
except Exception as e:  # noqa: BLE001
    print(f"sandbox not reachable at {URL}: {e}; skipped")
    sys.exit(0)

sid = f"gads_test_shap_{uuid.uuid4().hex[:8]}"


def run(code, timeout=300):
    d = httpx.post(f"{URL}/execute", json={"code": code, "session_id": sid, "timeout": timeout},
                   timeout=timeout * 2 + 15).json()
    if d.get("error"):
        raise RuntimeError(f"{d['error'].get('ename')}: {d['error'].get('evalue')}\n{d.get('stdout', '')[-2000:]}")
    return d.get("stdout", "")


SETUP = '''
import numpy as np, pandas as pd, os, tempfile
os.chdir(tempfile.mkdtemp())
rng = np.random.default_rng(0)
n = 1500
X = pd.DataFrame({"signal": rng.normal(size=n), "noise1": rng.normal(size=n),
                  "noise2": rng.normal(size=n),
                  "city": rng.choice(["a", "b", "c"], size=n)})
y_bin = (X["signal"] + 0.3 * rng.normal(size=n) > 0).astype(int)
y_multi = np.digitize(X["signal"] + 0.3 * rng.normal(size=n), [-0.5, 0.5])
y_reg = 3 * X["signal"] + 0.5 * rng.normal(size=n)
Xn = X.drop(columns="city")
tr, te = slice(0, 1000), slice(1000, None)
'''


def result(call):
    out = run(f"_r = {call}\n" + '''
import json as _j
print("RES:" + _j.dumps({k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else type(v).__name__)
                        for k, v in _r.items() if k not in ("importance_table", "importance")}
                       | {"shap_shape": list(_r["shap_values"].shape) if _r["shap_values"] is not None else None,
                          "cols": list(_r["importance_table"].columns),
                          "csv_has_shap": "mean_abs_shap" in open("feature_importance.csv").readline()}))
''')
    line = next(ln for ln in out.splitlines() if ln.startswith("RES:"))
    return json.loads(line[4:]), out


try:
    run(inspect.getsource(gads_feature_importance) + SETUP)

    print("1. tree model, binary (TreeExplainer)")
    t0 = time.time()
    r, out = result("gads_feature_importance(__import__('sklearn.ensemble', fromlist=['x'])"
                    ".RandomForestClassifier(n_estimators=50, random_state=0).fit(Xn[tr], y_bin[tr]), "
                    "Xn[te], y_bin[te], use_shap=True)")
    check("SHAP computed with the tree explainer", r["shap_available"] and r["shap_method"] == "tree", (r, out[-800:]))
    check("signal ranks first in both rankings",
          r["top_features"][0] == "signal" and r["shap_top_features"][0] == "signal", r)
    check("values for the sampled rows; mean_abs_shap in the table and the CSV",
          r["shap_shape"][:2] == [200, 3] and "mean_abs_shap" in r["cols"] and r["csv_has_shap"], r)
    check("rank agreement reported", isinstance(r["shap_rank_agreement"], float), r)
    print(f"     ({time.time() - t0:.1f}s)")

    print("2. tree model, multiclass")
    r, out = result("gads_feature_importance(__import__('sklearn.ensemble', fromlist=['x'])"
                    ".HistGradientBoostingClassifier(random_state=0).fit(Xn[tr], y_multi[tr]), "
                    "Xn[te], y_multi[te], use_shap=True)")
    check("per-class values, averaged into one ranking",
          r["shap_available"] and len(r["shap_shape"]) == 3 and r["shap_top_features"][0] == "signal",
          (r, out[-800:]))

    print("3. pipeline with a categorical column (model-agnostic explainer)")
    t0 = time.time()
    r, out = result('''gads_feature_importance(__import__("sklearn.pipeline", fromlist=["x"]).make_pipeline(
        __import__("sklearn.compose", fromlist=["x"]).make_column_transformer(
            (__import__("sklearn.preprocessing", fromlist=["x"]).OneHotEncoder(), ["city"]),
            remainder="passthrough"),
        __import__("sklearn.linear_model", fromlist=["x"]).LogisticRegression()).fit(X[tr], y_bin[tr]),
        X[te], y_bin[te], use_shap=True)''')
    check("SHAP via the permutation explainer, on the original columns",
          r["shap_available"] and r["shap_method"] == "permutation" and r["shap_shape"] == [100, 4],
          (r, out[-1200:]))
    check("signal first", r["shap_top_features"][:1] == ["signal"], r)
    print(f"     ({time.time() - t0:.1f}s)")

    print("4. linear regressor")
    r, out = result("gads_feature_importance(__import__('sklearn.linear_model', fromlist=['x'])"
                    ".Ridge().fit(Xn[tr], y_reg[tr]), Xn[te], y_reg[te], use_shap=True, shap_rows=50)")
    check("regressor explained on predict; shap_rows respected",
          r["shap_available"] and r["shap_method"] == "permutation" and r["shap_shape"] == [50, 3]
          and r["shap_top_features"][0] == "signal", (r, out[-800:]))

    print("5. failure and default")
    r, out = result('''gads_feature_importance(type("Broken", (__import__("sklearn.base", fromlist=["x"]).BaseEstimator,), {
        "fit": lambda self, X, y: self,
        "predict": lambda self, X: (_ for _ in ()).throw(RuntimeError("no")) if len(X) != 500 else __import__("numpy").zeros(len(X)),
        "score": lambda self, X, y: 0.5})(), Xn[te], y_reg[te], use_shap=True)''')
    check("a SHAP failure leaves permutation importance intact",
          not r["shap_available"] and r["shap_error"] and r["method"] == "permutation_holdout", (r, out[-800:]))
    r, out = result("gads_feature_importance(__import__('sklearn.linear_model', fromlist=['x'])"
                    ".Ridge().fit(Xn[tr], y_reg[tr]), Xn[te], y_reg[te])")
    check("use_shap off by default: no SHAP keys filled, no SHAP column",
          not r["shap_available"] and r["shap_values"] is None and "mean_abs_shap" not in r["cols"], r)
finally:
    httpx.post(f"{URL}/sessions/{sid}/reset", timeout=30)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All feature-importance SHAP checks passed.")
