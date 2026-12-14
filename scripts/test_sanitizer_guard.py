"""Offline check that GADS's own code rewrites survive GADS's own guards.

Two failures of run 742b3f6c (2026-12-13), neither the model's fault:

  1. `_sanitize_code` prepended a HistGradientBoosting fit/predict monkey-patch to any
     code naming the class, and `_detect_kernel_poisoning` (which runs after it) rejects
     exactly that pattern, so every such step was refused before it ran.
  2. When a streamed structured answer came back empty, the repair call sent it back as
     an empty assistant message, which Kimi refuses with a 400.

  3. (run 67aaf4aa) XGBoost/LightGBM code was renamed to HistGradientBoosting with the
     original arguments kept (subsample, num_leaves): a TypeError on correct code.

    PYTHONPATH=src uv run python scripts/test_sanitizer_guard.py
"""
import contextlib
import io
import sys

sys.path.insert(0, "src")

from gads.core.executor import _detect_kernel_poisoning, _sanitize_code
from gads.core.llm import STREAM_REPAIR_PROMPT, stream_repair_messages

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def sanitize(code):
    with contextlib.redirect_stdout(io.StringIO()):
        return _sanitize_code(code)


# 1. Model code that names a gradient-boosting class passes sanitize + guard.
CASES = {
    "hgb classifier": """
from sklearn.ensemble import HistGradientBoostingClassifier
model = HistGradientBoostingClassifier(max_iter=200, random_state=42)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
""",
    "hgb regressor": """
from sklearn.ensemble import HistGradientBoostingRegressor
reg = HistGradientBoostingRegressor().fit(X_train, y_train)
pred = reg.predict(X_test)
""",
    "xgboost": """
import xgboost as xgb
model = xgb.XGBClassifier(n_estimators=300)
model.fit(X_train, y_train)
""",
    "lightgbm": """
from lightgbm import LGBMClassifier
model = LGBMClassifier(n_estimators=100)
model.fit(X_train, y_train)
""",
    "hgb + feature_importances_": """
from sklearn.ensemble import HistGradientBoostingClassifier
model = HistGradientBoostingClassifier().fit(X_train, y_train)
fi = model.feature_importances_
""",
}
for name, code in CASES.items():
    out = sanitize(code)
    verdict = _detect_kernel_poisoning(out)
    check(f"sanitized '{name}' passes the poisoning guard", verdict is None, verdict or "")
    check(f"sanitized '{name}' patches no estimator method", "_HGBCOrig" not in out)

# XGBoost / LightGBM code reaches the kernel as written (both are installed; the old
# rename to HistGradientBoosting kept their own arguments and broke correct code).
for name, cls in (("xgboost", "XGBClassifier"), ("lightgbm", "LGBMClassifier")):
    out = sanitize(CASES[name])
    check(f"{name} code is not renamed", cls in out and "HistGradientBoosting" not in out, out)

# The guard itself still rejects a model's own monkey-patch.
patched = """
from sklearn.ensemble import HistGradientBoostingClassifier
_orig = HistGradientBoostingClassifier.fit
HistGradientBoostingClassifier.fit = lambda self, X, y: _orig(self, X.select_dtypes('number'), y)
"""
check("model-written monkey-patch is still rejected", _detect_kernel_poisoning(sanitize(patched)) is not None)

# 2. Stream repair never sends an empty assistant message.
base = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
for empty in ("", "   \n", None):
    with contextlib.redirect_stdout(io.StringIO()):
        msgs = stream_repair_messages(base, empty)
    check(f"empty stream {empty!r}: original request repeated", msgs == base)
    check(f"empty stream {empty!r}: input not mutated", len(base) == 2)
msgs = stream_repair_messages(base, "not json")
check("non-empty stream: assistant turn + repair prompt",
      msgs[2] == {"role": "assistant", "content": "not json"}
      and msgs[3] == {"role": "user", "content": STREAM_REPAIR_PROMPT} and len(msgs) == 4)
check("no message in any repair is empty",
      all((m.get("content") or "").strip() for m in stream_repair_messages(base, "x")))

print()
print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
