"""Regression guard: one consistent target from the manifest to the curves — no LLM, no DB.

Run 6bf85edf (hosted, 2026-12-08) reported ROC-AUC 0.367 for a model whose real test AUC was
0.566. The target held {0, 1, -1, NaN}; the classifier stage passed the raw y_test to the
curve native, which counted four classes, gave the model's two probability columns the
labels "-1.0" and "0.0" and averaged two meaningless curves. The audit saw NaN targets and
reported "underfitting" from all-NaN metrics; the EDA's manifest said `grouped` with no
group column because the model wrote `"column": ...`. Synthetic data only.

1. Curves: NaN labels dropped with their scores; 3 classes vs 2 probability columns
   refused; numeric labels ordered as sklearn's classes_ (2 before 10); string labels.
2. gads_follow_manifest: missing targets dropped before the split; a binary task with a
   3-class target refused; keep_classes keeps the named labels; multiclass not refused.
3. Manifest writer: grouped without a group column refused; a generic "column" key fills
   group_by; target_profile recorded. Applier: the target is never imputed.
4. Audit: NaN-target rows dropped (skipped when skore is not installed).
5. server._run_task_type: spec taxonomy first, the Router's label otherwise.

    PYTHONPATH=src uv run python scripts/test_target_consistency.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from gads.knowledge.native import NATIVE_SOURCE, native_closure  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


def kernel(*names, **bound):
    """A namespace holding only what the executor injects, plus kernel bindings."""
    ns = {"gads_emit_insight": lambda *a, **k: None, **bound}
    for n in names:
        for dep in native_closure(n):
            exec(NATIVE_SOURCE[dep], ns)
    return ns


rng = np.random.default_rng(0)
work = tempfile.mkdtemp(prefix="gads_target_")
os.chdir(work)

# ——— 1. curves ———————————————————————————————————————————————————————————————————
print("1. gads_plot_classification_curves")
ns = kernel("gads_plot_classification_curves")
plot = ns["gads_plot_classification_curves"]
n = 400
y = rng.integers(0, 2, n).astype(float)
p1 = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
prob = np.column_stack([1 - p1, p1])
y_nan = y.copy()
y_nan[rng.random(n) < 0.3] = np.nan
r = plot(pd.Series(y_nan), prob, emit_insights=False)
m = ~np.isnan(y_nan)
check("{0,1,NaN} is binary", r.get("mode") == "binary", r)
check("AUC equals roc_auc_score on labelled rows",
      r.get("roc_auc") is not None and abs(r["roc_auc"] - roc_auc_score(y[m], p1[m])) < 1e-9, r)

y_bad = y_nan.copy()
y_bad[:10] = -1
try:
    plot(pd.Series(y_bad), prob, emit_insights=False)
    check("3 classes vs 2 probability columns refused", False, "no error")
except ValueError as e:
    check("3 classes vs 2 probability columns refused", "mismatch" in str(e), e)

y_2_10 = np.where(y == 1, 10, 2)
r = plot(pd.Series(y_2_10), prob, emit_insights=False)
check("labels 2/10: positive is 10 (sklearn order)",
      abs(r["roc_auc"] - roc_auc_score(y_2_10 == 10, p1)) < 1e-9, r)

# A model trained on a recoded 0/1 target, scored against raw string labels whose positive
# label sorts FIRST ("churn" < "stay"): with the model's own labels given, refused.
y_raw = np.where(y == 1, "churn", "stay")
try:
    plot(pd.Series(y_raw), prob, class_labels=[0, 1], emit_insights=False)
    check("recoded target vs raw labels refused", False, "no error")
except ValueError as e:
    check("recoded target vs raw labels refused", "mismatch" in str(e), e)
r = plot(pd.Series(y), prob, class_labels=np.array([0, 1]), emit_insights=False)
check("class_labels int vs float y_true match", r.get("roc_auc") is not None
      and abs(r["roc_auc"] - roc_auc_score(y, p1)) < 1e-9, r)
r = plot(pd.Series(y_raw), prob[:, ::-1], class_labels=["churn", "stay"], emit_insights=False)
check("string labels with positive first, via classes_",
      abs(r["roc_auc"] - roc_auc_score(y_raw == "stay", 1 - p1)) < 1e-9, r)

y_str = np.where(y == 1, "yes", "no")
r = plot(pd.Series(y_str), prob, emit_insights=False)
check("string labels no/yes", abs(r["roc_auc"] - roc_auc_score(y_str == "yes", p1)) < 1e-9, r)

# ——— 2. gads_follow_manifest ——————————————————————————————————————————————————————
print("2. gads_follow_manifest")
N = 600
df = pd.DataFrame({"g": rng.integers(0, 40, N), "a": rng.normal(size=N),
                   "b": rng.normal(size=N)})
tgt = (df["a"] + rng.normal(size=N) > 0).astype(float)
tgt[rng.random(N) < 0.35] = np.nan
tgt[rng.choice(N, 12, replace=False)] = -1.0
df["t"] = tgt
df.to_csv("data.csv", index=False)
ns = kernel("gads_write_transformation_manifest", "gads_follow_manifest")
ns["gads_write_transformation_manifest"](
    {"a": {"scale": "standard"}, "b": {"impute": "median"}, "g": {},
     "t": {"impute": "mode"}},
    df=df, target_column="t", source_file="data.csv",
    split={"method": "grouped", "ratios": {"train": 0.7, "test": 0.3}, "column": "g"})
man = json.load(open("eda_transformations.meta.json"))
check("generic 'column' fills group_by", man["split"]["group_by"] == "g", man["split"])
tp = man.get("target_profile") or {}
check("target_profile records missing and classes",
      tp.get("n_missing") == int(df["t"].isna().sum()) and tp.get("n_classes") == 3, tp)

ns_bin = kernel("gads_follow_manifest", task_type="classification.binary")
try:
    ns_bin["gads_follow_manifest"]("eda_transformations.meta.json")
    check("binary task with 3 classes refused", False, "no error")
except ValueError as e:
    check("binary task with 3 classes refused", "keep_classes" in str(e), e)

prep = ns_bin["gads_follow_manifest"]("eda_transformations.meta.json", keep_classes=[0.0, 1.0])
y_all = pd.concat([prep["y_train"], prep["y_test"]])
check("missing targets dropped, counted",
      prep["n_missing_target_dropped"] == int(df["t"].isna().sum()) and not y_all.isna().any(),
      prep["n_missing_target_dropped"])
check("keep_classes keeps only 0/1", set(y_all.unique()) == {0.0, 1.0}
      and prep["dropped_classes"] == {"-1.0": 12}, prep["dropped_classes"])
check("target never imputed by the applier (mode recommendation ignored)",
      len(y_all) == int(df["t"].isin([0.0, 1.0]).sum()), len(y_all))
check("grouped split keeps groups apart",
      not set(prep["X_train"]["g"]) & set(prep["X_test"]["g"]))

# An EDA without a target (target_column null) that scaled the column later used as one.
man2 = dict(man, target_column=None)
man2["files"] = {"data.csv": {**man["files"]["data.csv"]}}
man2["files"]["data.csv"]["columns"] = {**man["files"]["data.csv"]["columns"],
                                         "t": {"recommended_impute": None, "recommended_scale": "standard",
                                               "recommended_encode": None, "flags": [], "rationale": ""}}
json.dump(man2, open("m_notarget.json", "w"))
prep = kernel("gads_follow_manifest", task_type="classification.multiclass")["gads_follow_manifest"](
    "m_notarget.json", target_column="t")
check("target named only at follow time is not scaled",
      set(pd.concat([prep["y_train"], prep["y_test"]]).unique()) <= {-1.0, 0.0, 1.0})

ns_multi = kernel("gads_follow_manifest", task_type="classification.multiclass")
prep = ns_multi["gads_follow_manifest"]("eda_transformations.meta.json")
check("multiclass task keeps 3 classes",
      set(pd.concat([prep["y_train"], prep["y_test"]]).unique()) == {-1.0, 0.0, 1.0})

# ——— 3. writer refuses a grouped split without its column ——————————————————————————
print("3. gads_write_transformation_manifest")
try:
    ns["gads_write_transformation_manifest"](
        {"a": {}}, df=df, target_column="t", source_file="data.csv",
        split={"method": "grouped", "ratios": {"train": 0.7, "test": 0.3}},
        write_path="m2.json")
    check("grouped without group column refused", False, "no error")
except ValueError as e:
    check("grouped without group column refused", "group" in str(e), e)

# ——— 4. audit ————————————————————————————————————————————————————————————————————
print("4. gads_audit_model")
try:
    import skore  # noqa: F401
    from sklearn.linear_model import LogisticRegression
    ns_a = kernel("gads_audit_model")
    X = df[["a"]].fillna(0)
    yy = df["t"].where(df["t"] != -1)
    half = N // 2
    res = ns_a["gads_audit_model"](LogisticRegression(), X_train=X.iloc[:half], y_train=yy.iloc[:half],
                                   X_test=X.iloc[half:], y_test=yy.iloc[half:], emit_insights=False)
    check("audit drops NaN-target rows", res.get("n_train") == int(yy.iloc[:half].notna().sum())
          and "error" not in res, res.get("error"))
except ImportError:
    print("  SKIP  skore not installed here (runs in the sandbox)")

# ——— 5. task type for the kernel ————————————————————————————————————————————————
print("5. server._run_task_type")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from types import SimpleNamespace
    from gads.core.server import _run_task_type
    intent = SimpleNamespace(task_type="classification.multiclass")
    check("spec taxonomy wins", _run_task_type({"taxonomy": {"task": ["classification.binary"]}}, intent)
          == "classification.binary")
    check("several spec tasks: Router's label", _run_task_type(
        {"taxonomy": {"task": ["classification.binary", "regression"]}}, intent) == "classification.multiclass")
    check("no spec, no intent: None", _run_task_type({}, None) is None)
    check("pinned multi-task recipe, no spec task: None",
          _run_task_type({}, SimpleNamespace(task_type="classification.binary"), True) is None)
    check("pinned, spec task declared: spec wins", _run_task_type(
        {"taxonomy": {"task": "classification.binary"}}, intent, True) == "classification.binary")
except Exception as e:  # server import needs GADS_DATABASE_URL
    print(f"  SKIP  server import ({type(e).__name__}: {e})")

print(f"\n{'ALL PASS' if not failures else f'{len(failures)} FAILED: {failures}'}")
sys.exit(1 if failures else 0)
