import asyncio
import ast
import uuid
import time
import contextlib
import re
import json
from typing import Optional, List, Tuple, Dict, Any
from gads.agents.workers.coder import CodeGeneratorAgent, CoderInput
from gads.tools.sandbox import make_sandbox, ExecutionResult, client_wait
from gads.core.models import Artifact, Task
from gads.core.database import engine
from gads.core.bus import bus
from gads.core.runtime_oracle import RuntimeOracle
from gads.core.handover import HandoverManager
from gads.core.error_ledger import (
    normalize_error_reason, record_error, record_resolution, common_pitfalls, remedy_for,
)
from gads.core.llm import (CodeGenerationError, LocalModelUnloaded, LocalModelUnavailable,
                           await_local_model, MAX_LOCAL_MODEL_RECOVERIES)
from gads.core.stdout_clean import clean_stdout
from gads.core import infeasibility as _infeasibility
from gads.core import retry_probe as _retry_probe
from sqlmodel import Session

# Estimator methods whose reassignment rewrites behaviour for every user of the class.
_PATCHABLE_METHODS = {"fit", "predict", "predict_proba", "transform", "fit_transform",
                      "score", "fit_predict", "decision_function"}


def _detect_kernel_poisoning(code: str):
    """Reject monkey-patching of estimator methods before it reaches the kernel.

    The pattern the model reaches for — save the original, then replace the class method —
    is correct exactly once and catastrophic on the second run. GADS retries generated code
    in the SAME persistent kernel, so attempt 2 re-executes the save line when the "original"
    is already the patch: `_safe_fit` -> `_orig_fit` -> `_safe_fit`, forever. Observed on
    2026-08-20, local run f4ebc44e: HistGradientBoostingClassifier.fit patched to drop
    non-numeric columns, RecursionError at 2962 frames on the retry. (GADS's own sanitizer
    prepended such a patch to any code naming HistGradientBoosting until 2026-12-13, so
    this guard rejected all of that code; the patch is gone.)

    Worse than a failed node: patching a CLASS mutates global kernel state, so every later
    caller inherits it — including the audited native invoked by the local fallback, which
    died with the identical error and could not rescue the run. The kernel is also preserved
    across replans for deterministic plans, so the poison outlives the replan that was meant
    to recover from it.

    Returns an actionable message, or None when the code is clean.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None          # the honesty gate below reports syntax errors properly
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (isinstance(target, ast.Attribute)
                    and target.attr in _PATCHABLE_METHODS
                    and isinstance(target.value, ast.Name)):
                owner = target.value.id
                return (
                    f"line {getattr(node, 'lineno', '?')}: `{owner}.{target.attr} = ...` "
                    f"monkey-patches an estimator method. This is banned: retries re-run "
                    f"your code in the SAME kernel, so the second run captures the already-"
                    f"patched function as the 'original' and recurses until RecursionError. "
                    f"It also corrupts the class for every later step, including the "
                    f"pre-written natives. "
                    f"REMEDY: handle column selection or dtype conversion INSIDE a Pipeline "
                    f"— use ColumnTransformer with make_column_selector(dtype_include=...) "
                    f"to route columns, or pass the already-prepared matrix. Never reassign "
                    f"a method on a class or an estimator instance."
                )
    return None


class ScopeViolationError(CodeGenerationError):
    """The generated code does a LATER node's job (assigns a variable a downstream node
    produces). Nothing runs: the attempt is rejected before execution and the model gets a
    remedy naming the owner of each variable."""

    def __init__(self, message, names):
        super().__init__(message)
        self.names = names


def _module_level_assignments(tree: ast.AST) -> set:
    """Names bound at module level (assign/annassign/augassign/for/with/walrus targets).
    Function and class bodies are skipped: a helper's local `predictor_ts` is not the
    kernel binding a later node relies on."""
    names: set = set()

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = [node.target]
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            targets = [node.target]
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            targets = [i.optional_vars for i in node.items if i.optional_vars is not None]
        for t in targets:
            for x in ast.walk(t):
                if isinstance(x, ast.Name):
                    names.add(x.id)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return names


def _scope_violations(code: str, forbidden: Dict[str, str]) -> Dict[str, str]:
    """{name: owning node} for every forbidden name the code binds at module level.

    `forbidden` maps each variable a LATER node of a deterministic (recipe) plan produces
    to that node. Measured 2026-10-02 on the forecasting recipe: 17/17 local node-1
    attempts bound later nodes' variables (predictor_ts, ts_df, best_model_mase, ...),
    0/4 cloud attempts did."""
    if not forbidden:
        return {}
    try:
        bound = _module_level_assignments(ast.parse(code))
    except SyntaxError:
        return {}
    return {n: forbidden[n] for n in sorted(bound & set(forbidden))}


def _extract_native_spans(stdout: str):
    """Split GADS_NATIVE_SPAN sentinel lines (one per native call, printed by the tracing
    wrapper in gads.knowledge.native) out of stdout. Returns (clean_stdout, [span dicts])."""
    try:
        from gads.knowledge.native import NATIVE_SPAN_PREFIX
    except Exception:
        return stdout, []
    if not stdout or NATIVE_SPAN_PREFIX not in stdout:
        return stdout, []
    spans, keep = [], []
    for line in stdout.split("\n"):
        i = line.find(NATIVE_SPAN_PREFIX)
        if i < 0:
            keep.append(line)
            continue
        try:
            spans.append(json.loads(line[i + len(NATIVE_SPAN_PREFIX):]))
            if line[:i].strip():
                keep.append(line[:i])
        except Exception:
            keep.append(line)
    return "\n".join(keep), spans


def _record_native_spans(spans, invocation: str) -> None:
    """Record native-node calls as MLflow spans under the current stage span.
    `invocation`: model_code (the Coder's program called it) | native_fallback |
    native_primary (production mode)."""
    if not spans:
        return
    try:
        from gads.core import tracing
        from gads.core.llm import trace_context
        ctx = trace_context.get() or {}
        for sp in spans:
            tracing.record_span(
                f"Native: {sp.get('name')}", ctx.get("trace_id"), ctx.get("parent_span_id"),
                sp.get("start_ns") or 0, sp.get("end_ns") or 0,
                metadata={"native": sp.get("name"), "invocation": invocation, "ok": sp.get("ok"),
                          "task_id": ctx.get("task_id"), "attempt": ctx.get("attempt")},
                output=sp.get("outputs"), error=sp.get("error"))
    except Exception as e:  # tracing must never break execution
        print(f"    [Executor] Warning: could not record native spans: {e}", flush=True)


def _record_scope_guard(attempt, forbidden: Dict[str, str], violations: Dict[str, str]) -> None:
    try:
        from gads.core import tracing
        from gads.core.llm import trace_context
        ctx = trace_context.get() or {}
        now = time.time_ns()
        tracing.record_span(
            "Scope Guard", ctx.get("trace_id"), ctx.get("parent_span_id"), now, now,
            metadata={"verdict": "violation" if violations else "pass", "attempt": attempt,
                      "task_id": ctx.get("task_id"), "forbidden": sorted(forbidden),
                      "violations": sorted(violations)},
            output=violations or None,
            error=(f"binds later nodes' variables: {sorted(violations)}" if violations else None))
    except Exception as e:
        print(f"    [Executor] Warning: could not record scope-guard span: {e}", flush=True)


def _parses(code: str) -> bool:
    """Does this text compile as Python? Used to gate repairs that can do harm."""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


_TELEMETRY_PREAMBLE = """
if '_gads_insights' not in globals(): _gads_insights = []
def gads_emit_insight(artifact, insight, evidence=""):
    _gads_insights.append({"artifact": artifact, "insight": insight, "evidence": evidence})
"""
_TELEMETRY_POSTAMBLE = """
import json as _json
print("GADS_INSIGHTS_JSON:" + _json.dumps(_gads_insights))
_gads_insights = [] # Clear for next task
"""


def wrap_for_execution(code: str) -> str:
    """The exact program the sandbox runs for a task: native definitions + telemetry hooks.

    Natives are keyword-routed (single source of truth in
    gads.knowledge.native.preamble_for_code, shared with kernel rehydration so replayed code
    gets the same definitions). Shared with scripts/eval_tier2.py so offline evaluation runs
    what production runs, not an approximation of it.
    """
    native = ""
    try:
        from gads.knowledge.native import preamble_for_code
        native, names = preamble_for_code(code)
        if names:
            print(f"    [Executor] Injecting native node preamble(s): {', '.join(names)}", flush=True)
    except Exception as e:
        print(f"    [Executor] Warning: Could not load native preambles: {e}", flush=True)
    return native + _TELEMETRY_PREAMBLE + "\n" + code + "\n" + _TELEMETRY_POSTAMBLE


def _call_arg_spans(code: str, func: str) -> List[Tuple[int, int]]:
    """(start, end) of the argument text of every `func(...)` call, parenthesis-balanced."""
    spans = []
    for m in re.finditer(r'\b' + re.escape(func) + r'\s*\(', code):
        depth, i = 1, m.end()
        while i < len(code) and depth:
            if code[i] == '(':
                depth += 1
            elif code[i] == ')':
                depth -= 1
            i += 1
        if depth == 0:
            spans.append((m.end(), i - 1))
    return spans


# A `.predict_proba(...)` call (one level of nested parentheses allowed) sliced to column 1.
_PROBA_COL1 = re.compile(r'(\.predict_proba\((?:[^()]|\([^()]*\))*\))\[:,\s*1\]')

# AutoGluon predictors whose predict_proba returns a pandas DataFrame (as_pandas=True default).
_AG_PREDICTOR_TYPES = {"TabularPredictor", "MultiModalPredictor"}


def _autogluon_proba_targets(code: str, kernel_state: Optional[Dict[str, Any]]):
    """Which names in `code` really hold an AutoGluon predictor or its predict_proba frame.

    Only these may have numpy-style `[:, n]` indexing rewritten to `.iloc`. sklearn's
    predict_proba returns an ndarray, where `.iloc` is an AttributeError, so the rewrite must
    be driven by evidence, never by the mere presence of `predict_proba` or a `y_prob` name.
    Evidence is the live kernel's recorded type or a binding visible in this code; anything
    ambiguous is left alone, because a missing `.iloc` fails loudly and a wrong one breaks
    correct code.
    """
    ks = kernel_state or {}
    predictors = {n for n, info in ks.items()
                  if isinstance(info, dict) and info.get("type") in _AG_PREDICTOR_TYPES}
    predictors |= set(re.findall(
        r'\b(\w+)\s*=\s*(?:\w+\.)*(?:TabularPredictor|MultiModalPredictor)(?:\.load)?\s*\(', code))

    frames = set()
    candidates = set(re.findall(r'\b(\w+)\[:,\s*\d+\]', code))
    for name in candidates:
        assigned = re.findall(r'^\s*' + re.escape(name) + r'\s*=(?!=)\s*(.+)$', code, re.MULTILINE)
        if assigned:
            receivers = [re.match(r'(\w+)\.predict_proba\s*\(', rhs.strip()) for rhs in assigned]
            if all(r and r.group(1) in predictors for r in receivers):
                frames.add(name)
        elif ((ks.get(name) or {}).get("type") == "DataFrame"
              and (ks.get(name) or {}).get("engine") != "polars"):  # sandbox labels polars "DataFrame" too; no .iloc there
            frames.add(name)
    return predictors, frames


def _sanitize_code(code: str, kernel_state: Optional[Dict[str, Any]] = None) -> str:
    """Rewrite broken library imports to sandbox-compatible equivalents.

    (lightgbm and xgboost used to fail at import time for a missing libgomp.so.1 and were
    renamed to sklearn's HistGradientBoosting; the sandbox now installs libgomp1 and both,
    so that rename is gone.)
    pickle is blocked by sandbox security policy.
    Replacements happen regardless of what the LLM generated.

    `kernel_state` (the executor's authoritative_state: name -> {"type", ...}) lets
    type-dependent rewrites check what an object actually is instead of guessing.
    """
    # Strip markdown code fences that leak into the code field. Local models
    # habitually wrap their output in ``` blocks despite the JSON schema; a
    # trailing fence is a guaranteed SyntaxError that burns every retry
    # (observed: gemma-4-12b fenced all 3 generations of a task, each dying
    # at the same parse error before its logic was ever executed).
    code = re.sub(r'^\s*```[a-zA-Z]*\s*$', '', code, flags=re.MULTILINE)

    # (Removed 2026-12-13: lightgbm/xgboost used to be rewritten to sklearn's
    # HistGradientBoosting here, from when the sandbox lacked them. Both are installed
    # (MyLocalStack sandbox requirements.lock), and the rename kept their own arguments
    # (subsample, num_leaves), so correct code failed with a TypeError about a class the
    # model never wrote: 5/5 December attempts, run 67aaf4aa.)

    # HistGradientBoosting uses max_iter, not n_estimators
    code = re.sub(
        r'(HistGradientBoosting(?:Classifier|Regressor)\s*\([^)]*?)n_estimators\s*=',
        r'\1max_iter=', code
    )

    # pickle → joblib
    code = re.sub(r'\bimport pickle\b', 'import joblib', code)
    code = re.sub(r'\bpickle\.dump\b', 'joblib.dump', code)
    code = re.sub(r'\bpickle\.load\b', 'joblib.load', code)

    # imblearn/imbalanced-learn not installed — strip imports and replace
    # SMOTE/fit_resample with a stratified subsample that actually works.
    if re.search(r'from imblearn|import imblearn', code):
        # Remove import lines
        code = re.sub(r'from imblearn[^\n]*\n', '', code)
        code = re.sub(r'import imblearn[^\n]*\n', '', code)
        # Replace SMOTE/resampler instantiation + fit_resample call patterns:
        # Pattern: X_res, y_res = SMOTE().fit_resample(X, y)
        # → stratified subsample kept at a 5:1 majority:minority ratio
        _smote_replacement = (
            "# imblearn not available — stratified subsample instead\n"
            "_sm_minority_mask = (_y_sm := _sm_y).astype(bool) if hasattr(_sm_y := y, 'values') else y.astype(bool)\n"
        )
        # Simpler: replace fit_resample calls with pass-through (data unchanged)
        code = re.sub(
            r'(\w+)\s*=\s*(?:SMOTE|RandomOverSampler|RandomUnderSampler|BorderlineSMOTE|ADASYN|NearMiss)\s*\([^)]*\)',
            r'# \1 = SMOTE() removed — imblearn not installed',
            code
        )
        code = re.sub(
            r'(\w+)\s*,\s*(\w+)\s*=\s*(\w+)\.fit_resample\((\w+)\s*,\s*(\w+)\)',
            r'\1, \2 = \4, \5  # fit_resample removed — using original data',
            code
        )
        print("  [Sanitizer] Stripped imblearn/SMOTE (not installed in sandbox)", flush=True)

    # (Removed 2026-12-13: an HGB "auto-numeric" fit/predict monkey-patch used to be
    # prepended here. `_detect_kernel_poisoning` rejects exactly that pattern, so every
    # step naming HistGradientBoosting was refused before it ran (run 742b3f6c), and the
    # patch recursed on a retry in the same kernel. Text columns in X now raise a normal
    # error that the retry feedback and variable probe explain.)

    # HistGradientBoosting has no native .feature_importances_ — patch it via split-gain sums.
    # Triggered when HGB is in code OR when feature_importances_ is accessed (the model may have
    # been created by a previous task and exist only in the kernel, not in this code block).
    if 'feature_importances_' in code:
        _fi_patch = """\
import numpy as _np_hgb_fi
def _hgb_fi_property(self):
    _fi = _np_hgb_fi.zeros(self.n_features_in_)
    for _stage in self._predictors:
        for _predictor in _stage:
            for _node in _predictor.nodes:
                if not bool(_node['is_leaf']):
                    _fi[int(_node['feature_idx'])] += max(0.0, float(_node['gain']))
    _s = _fi.sum()
    return _fi / _s if _s > 0 else _fi
from sklearn.ensemble import HistGradientBoostingClassifier as _HGBCls, HistGradientBoostingRegressor as _HGBReg
if not isinstance(vars(_HGBCls).get('feature_importances_'), property):
    _HGBCls.feature_importances_ = property(_hgb_fi_property)
    _HGBReg.feature_importances_ = property(_hgb_fi_property)
"""
        code = _fi_patch + "\n" + code

    # Multiclass log_loss fix: `log_loss(y, m.predict_proba(X)[:, 1])` is wrong for a
    # multiclass target, and the full matrix is right for binary and multiclass alike. So
    # drop the slice INSIDE log_loss(...) calls only. It used to be stripped everywhere once
    # `log_loss` appeared, which turned the correct binary idiom
    # `y_prob = m.predict_proba(X)[:, 1]` into a 2-D matrix: roc_auc_score then raised "y
    # should be a 1d array", and thresholding it raised "can't handle a mix of binary and
    # multiclass-multioutput targets" (26x on model-selection holdout_evaluation).
    if 'log_loss' in code:
        fixed = code
        for start, end in reversed(_call_arg_spans(code, 'log_loss')):
            fixed = fixed[:start] + _PROBA_COL1.sub(r'\1', fixed[start:end]) + fixed[end:]
        if fixed != code:
            code = fixed
            print("  [Sanitizer] Passed the full predict_proba matrix to log_loss", flush=True)

    # PyMC/Bambi multiprocessing fix: chains>1 forks processes in Docker which hang
    # indefinitely after sampling. Force single-chain execution regardless of LLM output.
    if re.search(r'\bchains\s*=\s*[2-9]\d*', code):
        code = re.sub(r'\bchains\s*=\s*[2-9]\d*', 'chains=1', code)
        print("  [Sanitizer] Forced chains=1 (multiprocessing unsafe in Docker sandbox)", flush=True)
    if re.search(r'\bcores\s*=\s*[2-9]\d*', code):
        code = re.sub(r'\bcores\s*=\s*[2-9]\d*', 'cores=1', code)
        print("  [Sanitizer] Forced cores=1 (multiprocessing unsafe in Docker sandbox)", flush=True)

    # Unregularized LR performance fix: penalty=None on large datasets diverges slowly.
    # Replace with C=1.0 (L2) for stable, fast convergence.
    if re.search(r'LogisticRegression\s*\([^)]*penalty\s*=\s*None', code):
        code = re.sub(r'\bpenalty\s*=\s*None', 'C=1.0', code)
        print("  [Sanitizer] Replaced penalty=None with C=1.0 in LogisticRegression (performance)", flush=True)

    # General ML training large-dataset guard: if code loads a CSV/parquet AND trains a
    # classifier or regressor but has no .sample() call, inject a 50K row cap.
    # AutoGluon, sklearn, xgboost, lightgbm all benefit; prevents Coder generation timeouts
    # on 100K+ row datasets when the Planner forgot the sample_rows constraint.
    _TRAINING_MARKERS = ['TabularPredictor', 'fit(', 'XGBClassifier', 'LGBMClassifier',
                         'RandomForestClassifier', 'GradientBoosting', 'HistGradientBoosting']
    _HAS_FILE_LOAD = re.search(r'read_csv|read_parquet|read_excel', code)
    _HAS_TRAINING = any(m in code for m in _TRAINING_MARKERS)
    _HAS_SAMPLE = 'sample(' in code or '.sample(' in code
    # Collaborative filtering must NEVER get the random row cap: interaction logs are
    # long-tailed, so a random subset shares almost no users/items and the k-core filter
    # downstream collapses the matrix (an 800k-review log became 10x13). Those recipes do
    # their own density-preserving reduction via gads_build_interaction_matrix(max_rows=...).
    # Note `_TRAINING_MARKERS` contains 'fit(', which CF's model.fit(matrix) matches.
    _CF_MARKERS = ('gads_build_interaction_matrix', 'gads_dense_core_sample',
                   'gads_recommend_and_evaluate', 'AlternatingLeastSquares', 'implicit',
                   'interaction_matrix', 'csr_matrix')
    _IS_CF = any(m in code for m in _CF_MARKERS)
    if _IS_CF and _HAS_FILE_LOAD and _HAS_TRAINING and not _HAS_SAMPLE:
        print("  [Sanitizer] Skipped row-cap guard: collaborative-filtering code "
              "(random sampling would destroy interaction density)", flush=True)
    if _HAS_FILE_LOAD and _HAS_TRAINING and not _HAS_SAMPLE and not _IS_CF:
        _ml_subsample_injection = (
            "# Auto-injected ML training guard: cap dataset at 50K rows to prevent timeout\n"
            "_ml_row_limit = 50_000\n"
            "if 'df' in dir() and hasattr(df, '__len__') and len(df) > _ml_row_limit:\n"
            "    print(f'[SampleGuard] Subsampling from {len(df):,} to {_ml_row_limit:,} rows')\n"
            "    _target = locals().get('target_col', globals().get('target_col', None))\n"
            "    if _target is None and 'target' in locals(): _target = locals()['target']\n"
            "    if _target is None and 'target' in globals(): _target = globals()['target']\n"
            "    _stratify_col = None\n"
            "    if _target is not None and _target in df.columns:\n"
            "        _vc = df[_target].value_counts()\n"
            "        if len(_vc) >= 2 and len(_vc) <= 20:\n"
            "            _stratify_col = _target\n"
            "    try:\n"
            "        if _stratify_col is not None:\n"
            "            _frac = _ml_row_limit / len(df)\n"
            "            df = df.groupby(_stratify_col, group_keys=False).apply(lambda x: x.sample(max(1, int(len(x) * _frac)), random_state=42, replace=False) if len(x) > 0 else x).reset_index(drop=True)\n"
            "            print('[SampleGuard] Stratified sampling applied successfully')\n"
            "        else:\n"
            "            df = df.sample(_ml_row_limit, random_state=42).reset_index(drop=True)\n"
            "    except Exception as e:\n"
            "        print(f'[SampleGuard] Stratified sampling failed: {e}. Falling back to random sampling.')\n"
            "        df = df.sample(_ml_row_limit, random_state=42).reset_index(drop=True)\n"
        )
        # Inject after the last read_csv/read_parquet line
        _load_match = list(re.finditer(r'(df\s*=\s*pd\.read_(?:csv|parquet|excel)\([^\n]+\))', code))
        if _load_match:
            last = _load_match[-1]
            insert_pos = last.end()
            code = code[:insert_pos] + "\n" + _ml_subsample_injection + code[insert_pos:]
        else:
            code = _ml_subsample_injection + code
        print("  [Sanitizer] Injected 50K ML training subsample guard", flush=True)

    # Remove hallucinated AutoGluon imports (these packages don't exist)
    if 'AutogluonModels' in code or 'from gads_emit_insight import' in code or 'autogluon.models' in code:
        code = re.sub(r'from AutogluonModels import [^\n]+\n?', '', code)
        code = re.sub(r'from gads_emit_insight import [^\n]+\n?', '', code)
        code = re.sub(r'from autogluon\.models import [^\n]+\n?', '', code)
        code = re.sub(r'import autogluon\.models[^\n]*\n?', '', code)
        print("  [Sanitizer] Removed hallucinated AutogluonModels/autogluon.models/gads_emit_insight imports", flush=True)

    # Remove hallucinated imports of the gads native helpers. Functions like
    # gads_causal_estimate_ate, gads_emit_insight, gads_automl_fit, and
    # gads_calibrate_threshold are INJECTED into the kernel by the executor preamble —
    # they are not importable modules. Local models often invent a wrapper module
    # (e.g. `import gads_utils`, `from gads_helpers import gads_causal_estimate_ate`),
    # which raises ModuleNotFoundError and, in local_only mode, cannot escalate away.
    # Stripping the import line is safe: there is no legitimate `gads*` package to import.
    if re.search(r'(?m)^[ \t]*(?:from|import)[ \t]+gads', code):
        code = re.sub(r'(?m)^[ \t]*from[ \t]+gads\w*[ \t]+import[^\n]*\n?', '', code)
        code = re.sub(r'(?m)^[ \t]*import[ \t]+gads\w*(?:[ \t]+as[ \t]+\w+)?[ \t]*\n?', '', code)
        print("  [Sanitizer] Removed hallucinated gads_* module imports (native helpers are kernel-injected)", flush=True)

    # Remove hallucinated causal library imports that do not exist as installed packages.
    # Note: `causalinference` (pip: CausalInference) IS a real package — do NOT strip it.
    _causal_hallucinations = ['causal_models', 'causal_inference_lib']
    if any(h in code for h in _causal_hallucinations):
        code = re.sub(r'(?:from causal_models|import causal_models)[^\n]*\n?', '', code)
        code = re.sub(r'(?:from causal_inference_lib|import causal_inference_lib)[^\n]*\n?', '', code)
        print("  [Sanitizer] Removed hallucinated causal library imports (causal_models/causal_inference_lib)", flush=True)

    # Strip causal_learn imports when used for DoWhy estimation tasks (wrong library).
    # The package is pip install causal-learn; correct import name is `causallearn` (no underscore).
    # Models sometimes write `from causal_learn import ...` (wrong name) or use it for effect
    # estimation (wrong purpose — causallearn is for structure discovery: PC/FCI/GES).
    # Strip the bad import; the skill/recipe provides the correct dowhy API instead.
    if 'causal_learn' in code or 'from cdt' in code:
        code = re.sub(r'(?:from causal_learn|import causal_learn)[^\n]*\n?', '', code)
        code = re.sub(r'(?:from cdt|import cdt)[^\n]*\n?', '', code)
        print("  [Sanitizer] Removed causal_learn/cdt imports (wrong library for DoWhy estimation)", flush=True)

    # Strip mock CausalModel class definitions — local model sometimes fakes the DoWhy class.
    # Pattern: class CausalModel: or class CausalModel(object): followed by indented body.
    # Removing the entire class definition prevents the fake object from shadowing the real one.
    if re.search(r'^class CausalModel[\s:(]', code, re.MULTILINE):
        code = re.sub(r'^class CausalModel[\s\S]*?(?=\n\S|\Z)', '', code, flags=re.MULTILINE)
        print("  [Sanitizer] Removed mock CausalModel class definition", flush=True)

    # Strip invalid backslash line-continuations inside parentheses and \) escape sequences.
    # Local model sometimes writes: func(arg1, \   or  method\) — both are syntax errors.
    # Safe to remove: inside open parens Python does implicit line continuation; \) is never valid.
    if '\\)' in code or re.search(r'\\ *\n', code):
        code = re.sub(r'\\\)', ')', code)               # \) → )
        code = re.sub(r'\\ *\n', '\n', code)            # trailing \ at end of line → bare newline
        print("  [Sanitizer] Stripped invalid backslash continuations (\\) and trailing \\)", flush=True)

    # Replace literal \n (backslash-n as two chars) before closing delimiters with a real newline.
    # Local model sometimes writes: CausalModel(graph=gml_string,\n) — syntax error outside strings.
    if '\\n' in code and re.search(r'\\n[)\],}]', code):
        code = re.sub(r'\\n([)\],}])', r'\n\1', code)
        print("  [Sanitizer] Replaced literal \\n-before-delimiter with real newline", flush=True)

    # Fix gml_string split across lines: model breaks a string literal at \n by inserting an actual newline.
    # Pattern: a gml_string assignment line ends with + " (opening an unclosed string literal),
    # and the next line contains the closing ".  Join them back into one line.
    if 'gml_string' in code:
        lines = code.split('\n')
        fixed_lines = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if 'gml_string' in line:
                stripped = line.rstrip()
                if stripped.endswith('+ "') or stripped.endswith("+ '"):
                    if i + 1 < len(lines):
                        fixed_lines.append(stripped + lines[i + 1].lstrip())
                        i += 2
                        print("  [Sanitizer] Joined split gml_string concatenation across lines", flush=True)
                        continue
            fixed_lines.append(line)
            i += 1
        code = '\n'.join(fixed_lines)

    # Unwrap def main(): — variables inside a function are local and invisible to other tasks
    if re.search(r'^def main\(\):', code, re.MULTILINE):
        lines = code.split('\n')
        new_lines, in_body, skip_rest = [], False, False
        for line in lines:
            if skip_rest:
                continue
            if line.rstrip() == 'def main():':
                in_body = True
                continue
            if in_body:
                if line.startswith('    '):
                    stripped = line[4:]
                    if stripped.strip() in ('return None', 'return'):
                        continue
                    new_lines.append(stripped)
                elif line.strip() == '':
                    if not new_lines or new_lines[-1] != '':
                        new_lines.append('')
                else:
                    in_body = False
                    if line.strip().startswith('if __name__'):
                        skip_rest = True
                    else:
                        new_lines.append(line)
            else:
                new_lines.append(line)
        code = '\n'.join(new_lines)
        print("  [Sanitizer] Unwrapped def main(): → global scope", flush=True)

    # Fix capitalized CSV filename: Creditcard.csv / CreditCard.csv → creditcard.csv
    code = re.sub(r"pd\.read_csv\(['\"]([Cc]redit[Cc]ard\.csv)['\"]\)", "pd.read_csv('creditcard.csv')", code)

    # Ensure df_clean is defined before use — guard against model defining it inside a branch
    if 'df_clean' in code and 'df_clean = ' not in code and 'df_clean=' not in code:
        code = "df_clean = df.drop(columns=drop_cols if 'drop_cols' in dir() else [], errors='ignore')\n" + code
        print("  [Sanitizer] Injected df_clean = df.drop(...) guard at top", flush=True)

    # Fix AutoGluon .fit() argument: Presets= → presets= (case-sensitive keyword)
    code = re.sub(r"\bPresets\s*=", "presets=", code)
    if 'presets=' in code.lower() and 'Presets=' not in code:
        pass  # already fixed or was correct
    elif re.search(r'\bPresets\s*=', code):
        print("  [Sanitizer] Fixed Presets= → presets= in .fit() call", flush=True)

    # Fix "unexpected character after line continuation" — trailing space after backslash
    if '\\ \n' in code or '\\\t\n' in code:
        code = re.sub(r'\\[ \t]+\n', '\n', code)
        print("  [Sanitizer] Removed trailing space after backslash line continuation", flush=True)

    # Fix stratify=target_col (string) → stratify=df[target_col] (Series) in train_test_split
    if 'stratify=target_col' in code:
        code = code.replace('stratify=target_col', 'stratify=df_clean[target_col] if "df_clean" in dir() else df[target_col]')
        print("  [Sanitizer] Fixed stratify=target_col → stratify=df[target_col]", flush=True)

    # Fix common local-model typo: target_mol (OCR-like confusion) → target_col
    if 'target_mol' in code:
        code = code.replace('target_mol', 'target_col')
        print("  [Sanitizer] Fixed target_mol → target_col typo", flush=True)

    # Fix common local-model typo: minority_class_fract → minority_class_frac
    if 'minority_class_fract' in code:
        code = code.replace('minority_class_fract', 'minority_class_frac')
        print("  [Sanitizer] Fixed minority_class_fract → minority_class_frac typo", flush=True)

    # Fix duplicate closing square brackets on df access: df[col]] → df[col]
    #
    # Guarded by a parse check, because the naive pattern CORRUPTS WORKING CODE: on
    # `df[['t','y']]` — the standard multi-column selection — `[^\]\n]+` happily captures
    # `['t','y'` and the rewrite emits `df[['t','y']`, a SyntaxError. Measured on a 35-
    # example holdout (scripts/eval_coder.py): it broke 5 of 26 parseable generations
    # while rescuing 2, a net loss the model was then blamed for.
    #
    # Now: only attempt the repair on code that does not already parse, exclude nested
    # `[` from the capture, and keep the result only if it actually parses — the same
    # verified-repair discipline the stray-indent fix above uses.
    if 'df[' in code and not _parses(code):
        repaired = re.sub(r'df\[([^\[\]\n]+)\]\]', r'df[\1]', code)
        if repaired != code and _parses(repaired):
            code = repaired
            print("  [Sanitizer] Fixed duplicate closing brackets on df", flush=True)

    # Fix dictionary keys from gads_causal_estimate_ate return
    if 'gads_causal_estimate_ate' in code:
        code = code.replace('result["subset_new_effectiveness"]', 'result["subset_new_effect"]')
        code = code.replace('result["placebo_new_effectiveness"]', 'result["placebo_new_effect"]')
        code = code.replace('result["causal_"]', 'result["causal_estimate"]')
        code = code.replace('result["causal_estimate_"]', 'result["causal_estimate"]')
        code = code.replace('treatment=treatment_lane', 'treatment=treatment_col')
        print("  [Sanitizer] Standardized gads_causal_estimate_ate return keys", flush=True)

    # AutoGluon predict_proba returns a DataFrame, not an ndarray; fix numpy-style [:, n]
    # indexing, but ONLY on objects shown to be AutoGluon's (see _autogluon_proba_targets).
    # This used to fire on any predict_proba / y_prob[:, n], rewriting correct sklearn code
    # into `.iloc` on an ndarray (edf7f79).
    if '[:,' in code:
        predictors, frames = _autogluon_proba_targets(code, kernel_state)
        before = code
        for recv in predictors:
            code = re.sub(r'\b(' + re.escape(recv) + r'\.predict_proba\((?:[^()]|\([^()]*\))*\))\[:,\s*(\d+)\]',
                          r'\1.iloc[:, \2]', code)
        for name in frames:
            code = re.sub(r'\b' + re.escape(name) + r'\[:,\s*(\d+)\]', name + r'.iloc[:, \1]', code)
        if code != before:
            print("  [Sanitizer] Fixed AutoGluon predict_proba numpy-style indexing → .iloc", flush=True)

    # Fix non-existent pandas API: is_datetime64_ns → is_datetime64_any_dtype
    if 'is_datetime64_ns' in code:
        code = code.replace('pd.api.types.is_datetime64_ns(', 'pd.api.types.is_datetime64_any_dtype(')
        code = code.replace('.is_datetime64_ns(', '.is_datetime64_any_dtype(')
        print("  [Sanitizer] Replaced is_datetime64_ns with is_datetime64_any_dtype", flush=True)

    # AutoGluon feature_importance timeout guard: permutation importance over the full
    # test set (10K+ rows, 5 shuffle sets) easily exceeds the 600s sandbox limit.
    # Force subsample_size=1000, num_shuffle_sets=1 only when the call is completely
    # unguarded. A num_shuffle_sets kwarg means the author already addressed the cost
    # (the skill pattern pre-subsamples into fi_df) — appending here would duplicate
    # the kwarg and turn valid code into a SyntaxError.
    if 'feature_importance(' in code and 'subsample_size' not in code and 'num_shuffle_sets' not in code:
        code = re.sub(
            r'\.feature_importance\(([^)]*?)\)',
            lambda m: '.feature_importance(' + m.group(1).rstrip(', ') +
                      (', ' if m.group(1).strip() else '') +
                      'subsample_size=1000, num_shuffle_sets=1)',
            code
        )
        print("  [Sanitizer] Injected subsample_size=1000, num_shuffle_sets=1 into feature_importance() call", flush=True)

    # DoWhy CausalModel large-dataset guard: inject a 20K subsample before CausalModel
    # construction if no subsample is present. PSM/DML on 284K rows times out.
    if 'CausalModel' in code and 'sample(' not in code and 'df_sample' not in code:
        _subsample_injection = (
            "# Auto-injected subsample guard: causal estimation needs ≤20K rows\n"
            "_causal_n_limit = 20000\n"
            "if len(df) > _causal_n_limit:\n"
            "    print(f'Subsampling df from {len(df)} to {_causal_n_limit} rows for causal estimation')\n"
            "    df = df.sample(_causal_n_limit, random_state=42).reset_index(drop=True)\n"
        )
        code = _subsample_injection + code
        print("  [Sanitizer] Injected 20K subsample guard for CausalModel usage", flush=True)

    code = _repair_native_kwarg_case(code)
    code = _repair_stray_indent(code)
    return code


def _repair_native_kwarg_case(code: str) -> str:
    """Lower-case capitalized keyword arguments in calls to gads_* native nodes.

    Small local models capitalize identifiers unpredictably — observed across runs:
    `user_col` -> `User_Col`, `method` -> `Method`. Against a native with a fixed signature
    that is an immediate `TypeError: unexpected keyword argument`, and each variant is a
    *different* error string, so the adaptive retry policy never sees a repeat and burns the
    whole budget on a one-character problem.

    Safe because it is signature-verified: a name is rewritten only when the lower-cased form
    is a real parameter of that specific native AND the written form is not. Unknown functions
    and genuinely wrong kwargs are left alone for the normal error feedback to handle.
    """
    import re as _re
    if "gads_" not in code:
        return code
    try:
        import inspect as _inspect
        from gads.knowledge.native import NATIVE_REGISTRY
        params = {name: set(_inspect.signature(fn).parameters)
                  for name, fn in NATIVE_REGISTRY.items()}
    except Exception:
        return code

    fixed = []

    def _fix_call(m):
        fname, args = m.group(1), m.group(2)
        valid = params.get(fname)
        if not valid:
            return m.group(0)

        def _fix_kw(km):
            kw = km.group(1)
            if kw in valid:
                return km.group(0)
            low = kw.lower()
            if low in valid:
                fixed.append(f"{fname}({kw}->{low})")
                return f"{low}{km.group(2)}"
            return km.group(0)

        # Only rewrite top-level `Name =` kwarg positions, never `==` comparisons.
        new_args = _re.sub(r"\b([A-Za-z_]\w*)(\s*=(?!=))", _fix_kw, args)
        return f"{fname}({new_args}"

    # Match up to the call's argument text; nested parens are handled by the kwarg regex
    # operating on whatever it captured, which is sufficient for these flat native calls.
    out = _re.sub(r"\b(gads_\w+)\(([^)]*)", _fix_call, code)
    if fixed:
        print(f"  [Sanitizer] Fixed native kwarg casing: {', '.join(sorted(set(fixed))[:5])}",
              flush=True)
    return out


def _repair_stray_indent(code: str) -> str:
    """Strip stray leading whitespace that makes otherwise-valid code unparseable.

    Small local models routinely emit a top-level statement with one accidental leading
    space — "unexpected indent" is one of the most common failure signatures we see, and it
    burns the whole retry budget on code that is otherwise correct (an observed case differed
    from working code by exactly one character, on an optional insight-emitting call).

    Only fixes lines that are indented while the preceding logical line is itself at column 0
    and does NOT open a block, and only accepts the result if it actually parses. Verification
    by `ast.parse` is what makes this safe: a repair that changes meaning cannot be accepted,
    and anything unparseable for another reason is returned untouched for the normal
    error-feedback loop to handle.
    """
    import ast as _ast
    try:
        _ast.parse(code)
        return code
    except SyntaxError:
        pass

    lines = code.split("\n")
    prev_idx = None
    repaired, fixed = list(lines), 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent > 0 and prev_idx is not None:
            # Read the REPAIRED previous line, not the original: when a model emits a
            # whole program uniformly indented (every line after the first at col 4),
            # only line 2 has an original predecessor at col 0. Comparing against the
            # original stopped the repair dead after one line, the partial result
            # failed to parse, and the entire repair was discarded. Cascading down the
            # repaired text flattens the whole block; `opens_block` still guards real
            # nesting, since a dedented `def foo():` correctly blocks its body.
            prev = repaired[prev_idx]
            prev_s = prev.strip()
            prev_indent = len(prev) - len(prev.lstrip())
            opens_block = prev_s.endswith((":", "\\", ",", "(", "[", "{"))
            if prev_indent == 0 and not opens_block:
                repaired[i] = line.lstrip()
                fixed += 1
        prev_idx = i

    if fixed:
        candidate = "\n".join(repaired)
        try:
            _ast.parse(candidate)
            print(f"  [Sanitizer] Repaired {fixed} stray-indent line(s) "
                  f"(verified by re-parsing)", flush=True)
            return candidate
        except SyntaxError:
            pass
    return code


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ARROW = re.compile(r"^-+>\s*\d+\s?(.*)$")
FAILING_LINE_CHARS = 200


def failing_lines(traceback_parts) -> List[str]:
    """The line(s) of the step's OWN code where it failed, from an IPython traceback (list of
    ANSI-coloured strings). Frames in the cell are "Cell In[n], line k"; library frames start
    with "File" and are skipped. Returns the outermost cell line (the call site) and, when the
    error surfaced deeper in a function the step defined, the innermost one too. A syntax error
    has no arrow: its source line follows the "Cell In" header. Without these the retry was
    told only "ValueError: ..." and had to guess which of ~90 lines raised it (run 2c1be036)."""
    if not isinstance(traceback_parts, list):
        return []
    found: List[str] = []
    for part in traceback_parts:
        text = _ANSI.sub("", str(part))
        lines = text.splitlines()
        if not lines or not lines[0].strip().startswith("Cell In["):
            continue
        hit = None
        for ln in lines[1:]:
            m = _ARROW.match(ln.strip())
            if m:
                hit = m.group(1)
        if hit is None and len(lines) > 1 and "Error" in text:   # SyntaxError / IndentationError
            hit = lines[1]
        if hit and hit.strip():
            found.append(hit.strip()[:FAILING_LINE_CHARS])
    if len(found) > 2:
        found = [found[0], found[-1]]
    return found if len(found) < 2 or found[0] != found[1] else found[:1]


def _failing_line_note(error: Dict[str, Any]) -> str:
    lines = failing_lines((error or {}).get("traceback"))
    if not lines:
        return ""
    if len(lines) == 1:
        return f"\n    FAILING LINE: {lines[0]}"
    return f"\n    FAILING LINE: {lines[0]}\n    (raised inside it at: {lines[1]})"


OUTPUT_TAIL_LINES = 8
OUTPUT_TAIL_CHARS = 400


def output_tail(stdout) -> str:
    """The last lines a failed attempt printed, cleaned (progress-bar redraws collapsed, GADS
    telemetry dropped) and capped at OUTPUT_TAIL_LINES lines / OUTPUT_TAIL_CHARS chars.
    What the step printed just before raising usually shows the object it then misused
    (run e926347b printed a DataFrame, then treated it as a dict on the retry)."""
    text = clean_stdout(str(stdout or ""))
    lines = [ln.rstrip()[:160] for ln in text.split("\n")
             if ln.strip() and not ln.lstrip().startswith("GADS_")]
    tail = "\n".join(lines[-OUTPUT_TAIL_LINES:])
    if len(tail) > OUTPUT_TAIL_CHARS:
        tail = "…" + tail[-OUTPUT_TAIL_CHARS:]
    return tail


def render_error_feedback(error_history, last_output: str = "", last_probe: str = "") -> str:
    """Every failed attempt's entry (each capped by _truncate_error_msg), most recent last;
    the most recent one also gets what it printed before failing and, after a structure
    error, what the failing line's variables hold (retry_probe). Only the latest: older
    output and kernel state are stale and would cost a small model's context on every retry."""
    out = "\n".join(f"  Attempt {i + 1} — {_truncate_error_msg(m)}"
                     for i, m in enumerate(error_history))
    if last_output:
        out += ("\n    OUTPUT PRINTED BEFORE THE ERROR (last lines):\n"
                + "\n".join("      " + ln for ln in last_output.split("\n")))
    if last_probe:
        out += last_probe
    return out


def _truncate_error_msg(msg, limit=1200):
    """Cap one attempt's error text before it is fed back to the Coder.

    A single sklearn error can carry multi-KB of concatenated label values
    ("Labels in y_true and y_pred ... Got y_true=[...]"), which crowds out the task
    and the prior attempts on a small local context window. Keep the head (exception
    type + the start of the message, where the actual cause is) and the tail (where
    assertion detail usually sits), drop the middle.
    """
    msg = str(msg)
    if len(msg) <= limit:
        return msg
    head = int(limit * 0.7)
    tail = limit - head
    return (msg[:head] + f"\n    … [{len(msg) - limit} chars of error text elided] …\n"
            + msg[-tail:])


class _SkipProbe(Exception):
    """Internal: the structural probe does not run after a failed execution."""


class ExecutionManager:
    """Manages the Code-Execution-Feedback loop."""

    def __init__(self, sandbox_url: Optional[str] = None):
        self.coder = CodeGeneratorAgent()
        self.sandbox = make_sandbox(base_url=sandbox_url)
        self.handover = HandoverManager(sandbox_url=sandbox_url)
        self.authoritative_state: Dict[str, Any] = {}
        self.file_schemas: Dict[str, Any] = {}  # populated by server after schema probe
        # Signatures of variables produced by COMPLETED upstream nodes. A later node may
        # rebind a variable it declares in its own `produces`; silently rebinding someone
        # else's output is a contract violation (see check_state_drift).
        self.protected_state: Dict[str, str] = {}
        # The same rule applied INSIDE containers: the shallow signature of a dict of
        # DataFrames is just "dict|len=3", so a failed attempt that de-duplicated one of the
        # frames in place went unseen and the native fallback computed on it (local run
        # 90ce8855: `tables['subscriptions.csv']` 385 -> 277 rows). Recorded by a kernel
        # probe at the start of the next run_task, before any later code runs.
        self.protected_deep: Dict[str, str] = {}
        self._pending_deep: List[str] = []

    @staticmethod
    def _signature(var_info: Any) -> str:
        """Cheap identity for a kernel variable: type plus shape/length where it has one.
        Shape is what matters here — the failure this guards against swapped a 4,000-row
        test split for a 46,842-row full dataset, which any shape check catches."""
        if not isinstance(var_info, dict):
            return str(type(var_info).__name__)
        parts = [str(var_info.get("type", "?"))]
        for key in ("shape", "length", "len"):
            if var_info.get(key) is not None:
                parts.append(f"{key}={var_info[key]}")
        return "|".join(parts)

    def record_produced_state(self, produces) -> None:
        """Freeze the signatures of a completed node's declared outputs."""
        for name in (produces or []):
            info = self.authoritative_state.get(name)
            if info is not None:
                self.protected_state[name] = self._signature(info)
            pending = self.__dict__.setdefault("_pending_deep", [])
            if name not in pending:
                pending.append(name)

    # Kernel-side structural fingerprint: type and shape, recursing into dict / list /
    # tuple values (keys included, bounded depth and width). Shapes only, never values,
    # so it flags exactly what the shallow signature flags (rows or columns added or
    # dropped, a binding swapped) but also when it happens inside a container.
    _DEEP_PROBE = r"""
def __gads_fp(_v, _d=0):
    _t = type(_v).__name__
    _sh = getattr(_v, "shape", None)
    if _sh is not None and not callable(_sh):
        try:
            return _t + str(tuple(int(_x) for _x in _sh))
        except Exception:
            return _t
    if _d >= 3:
        return _t
    if isinstance(_v, dict):
        # Key order carries no meaning: a dict rebuilt in another order is unchanged.
        try:
            _items = sorted(_v.items(), key=lambda _kv: str(_kv[0]))[:200]
        except Exception:
            _items = list(_v.items())[:200]
        return _t + "{" + ",".join(str(_k)[:60] + ":" + __gads_fp(_x, _d + 1) for _k, _x in _items) + (",…" if len(_v) > 200 else "") + "}"
    if isinstance(_v, (list, tuple)):
        if any(getattr(_x, "shape", None) is not None or isinstance(_x, (dict, list, tuple)) for _x in _v[:200]):
            return _t + "[" + ",".join(__gads_fp(_x, _d + 1) for _x in _v[:200]) + "]"
        return _t + "[len=" + str(len(_v)) + "]"
    return _t
import json as __gads_json
print("GADS_DEEP_FP:" + __gads_json.dumps({_n: __gads_fp(globals()[_n]) for _n in __GADS_NAMES__ if _n in globals()}))
del __gads_fp
"""

    async def _deep_fingerprints(self, names, project_id, session_id) -> Dict[str, str]:
        """Structural fingerprints of kernel variables. Fail-open: {} on any error."""
        if not names:
            return {}
        try:
            res = await asyncio.wait_for(self.sandbox.execute(
                self._DEEP_PROBE.replace("__GADS_NAMES__", repr(list(names))),
                project_id=project_id, session_id=session_id, timeout=30.0), timeout=client_wait(30.0))
            line = next((ln for ln in (res.stdout or "").splitlines()
                         if ln.startswith("GADS_DEEP_FP:")), None)
            return json.loads(line.split(":", 1)[1]) if line else {}
        except Exception:
            return {}

    async def freeze_pending_state(self, project_id, session_id) -> None:
        """Record deep fingerprints of outputs frozen since the last call."""
        names, self._pending_deep = getattr(self, "_pending_deep", []), []
        fps = await self._deep_fingerprints(names, project_id, session_id)
        self.__dict__.setdefault("protected_deep", {}).update(fps)

    async def check_deep_drift(self, own_produces, project_id, session_id) -> list:
        """check_state_drift's rule applied inside containers (see protected_deep)."""
        declared = set(own_produces or [])
        protected = getattr(self, "protected_deep", {})
        names = [n for n in protected if n not in declared]
        if not names:
            return []
        now = await self._deep_fingerprints(names, project_id, session_id)
        drifted = []
        for n in names:
            if n in now and now[n] != protected[n]:
                before, after = protected[n], now[n]
                if len(before) + len(after) > 400:
                    before, after = before[:200] + "…", after[:200] + "…"
                drifted.append(f"`{n}` changed inside: {before} -> {after}")
        return drifted

    async def _variable_probe(self, ename, evalue, error, project_id, session_id) -> str:
        """After a structure error, describe what the failing line's variables hold
        (core/retry_probe.py), for the retry. Fail-open: any problem returns ""."""
        try:
            if not _retry_probe.is_structure_error(ename, evalue):
                return ""
            targets = _retry_probe.probe_targets(failing_lines((error or {}).get("traceback")))
            if not targets:
                return ""
            probe = await asyncio.wait_for(self.sandbox.execute(
                _retry_probe.probe_code(targets), project_id=project_id,
                session_id=session_id, timeout=15.0), timeout=client_wait(15.0))
            described = _retry_probe.parse_probe(probe.stdout)
            if described:
                print(f"    [Executor] 🔎 Variable probe for the retry: "
                      f"{', '.join(described)}", flush=True)
            return _retry_probe.probe_note(described)
        except Exception:
            return ""

    async def _missing_outputs(self, names, kernel_state, project_id, session_id) -> list:
        """Declared outputs not bound in the kernel after a successful execution.

        kernel_state is the sandbox's post-run snapshot, but it omits callables. So a name
        absent from it is confirmed with a one-line probe before a node is failed for it.
        Fail-open: if the snapshot is empty or the probe errors, report nothing."""
        if not kernel_state:
            return []
        candidates = [n for n in names if n not in kernel_state]
        if not candidates:
            return []
        try:
            probe = await asyncio.wait_for(self.sandbox.execute(
                "import json as _jo\nprint('GADS_MISSING_OUTPUTS:' + _jo.dumps("
                f"[_n for _n in {candidates!r} if _n not in globals()]))",
                project_id=project_id, session_id=session_id, timeout=30.0), timeout=client_wait(30.0))
            line = next((ln for ln in (probe.stdout or "").splitlines()
                         if ln.startswith("GADS_MISSING_OUTPUTS:")), None)
            return json.loads(line.split(":", 1)[1]) if line else []
        except Exception:
            return []

    async def _column_violation(self, contract, exec_result, model) -> Optional[str]:
        """execution_hub.column_violation on this attempt's state; marks the result as
        checked so the server's backstop does not ask the model a second time. Fail-open."""
        try:
            from gads.core.execution_hub import column_violation
            err = await column_violation(contract, exec_result.stdout or "",
                                         self.authoritative_state, model or "local_model")
            exec_result.columns_checked = True
            return err
        except Exception as e:
            print(f"    [Executor] Column check skipped ({e})", flush=True)
            return None

    async def _missing_metrics(self, names, project_id, session_id) -> list:
        """Required metrics not bound as numeric scalars after a successful execution.

        The same test as the server's post-task metrics guarantee (a global that float()
        accepts), run here so that a miss goes through the retry feedback. Before this, the
        server's check was the only one: it sits after run_task, so on local routing (no
        escalation) one unbound scalar failed the task on its first attempt and cost a whole
        plan attempt (run 89d3e035: `n_samples`, twice). Fail-open: a probe error reports
        nothing and the server-side check stays as the backstop."""
        names = [n for n in (names or []) if isinstance(n, str) and n.isidentifier()]
        if not names:
            return []
        try:
            probe = await asyncio.wait_for(self.sandbox.execute(
                "import json as _jm\n"
                "def _gads_num(_v):\n"
                "    try:\n"
                "        _f = float(_v)\n"
                "        return _f == _f and abs(_f) != float('inf')\n"
                "    except Exception:\n"
                "        return False\n"
                f"print('GADS_MISSING_METRICS:' + _jm.dumps([_n for _n in {names!r} "
                "if globals().get(_n) is None or not _gads_num(globals().get(_n))]))",
                project_id=project_id, session_id=session_id, timeout=30.0), timeout=client_wait(30.0))
            line = next((ln for ln in (probe.stdout or "").splitlines()
                         if ln.startswith("GADS_MISSING_METRICS:")), None)
            return json.loads(line.split(":", 1)[1]) if line else []
        except Exception:
            return []

    def check_state_drift(self, own_produces) -> list:
        """Report upstream outputs this node changed without declaring them.

        The rule is deliberately narrow so it cannot fire on legitimate work: a node may
        rebind anything it lists in its own `produces` (holdout_evaluation genuinely refits
        `tuned_model`), but rebinding an upstream node's output it never declared is a
        contract violation.

        This exists because of a SILENT correctness failure, not a crash (local run
        22a8524e, 2026-08-20): a failed attempt at holdout_evaluation rebound `X_test` to
        the full 46,842-row dataset — target column included — and the native fallback then
        computed the run's headline metrics on it. macro_f1 came out at 0.8211, indis-
        tinguishable from the legitimate cloud runs, and the CompletenessVerifier passed it
        because completeness is not correctness. Nothing anywhere would have caught it.
        """
        declared = set(own_produces or [])
        drifted = []
        for name, before in self.protected_state.items():
            if name in declared:
                continue
            info = self.authoritative_state.get(name)
            if info is None:
                continue
            now = self._signature(info)
            if now != before:
                drifted.append(f"`{name}` changed from {before} to {now}")
        return drifted

    def _capture_attempt(self, outcome: str, raw_output: Optional[str], executed_code: Optional[str],
                         error: Optional[str], task_id, task_description: str,
                         recipe_id: Optional[str]) -> None:
        """Record this Coder generation for distillation (core/distill_capture.py). Never raises."""
        try:
            from gads.core.distill_capture import record_attempt
            record_attempt(model=self.coder.model_str, render=getattr(self.coder, "last_render", None),
                           raw_output=raw_output, executed_code=executed_code, outcome=outcome,
                           error=error, task_id=str(task_id) if task_id else None,
                           task_description=task_description, recipe_id=recipe_id)
        except Exception:
            pass

    async def run_task(
        self, 
        task_description: str, 
        project_id: uuid.UUID, 
        session_id: str = "default",
        skills_context: Optional[str] = None,
        task_id: Optional[uuid.UUID] = None,
        stdout_callback = None,
        stream_callback = None,
        cancel_check = None,
        state_summary: Optional[str] = None,
        recipe_id: Optional[str] = None,
        recipe_version: Optional[str] = None,
        fallback_native: Optional[str] = None,
        fallback_call: Optional[str] = None,
        fallback_mode: str = "none",
        run_mode: str = "research",
        model_required: bool = False,
        max_attempts: int = 10,
        scope_forbidden: Optional[Dict[str, str]] = None,
        prior_feedback: Optional[str] = None,
    ) -> Tuple[ExecutionResult, str]:
        """
        Runs the full loop with State Introspection. 
        Does NOT handle DB persistence (caller must do that).
        """
        # Upstream outputs completed since the last task: fingerprint them now, before
        # this task's code can touch them (see protected_deep).
        if getattr(self, "_pending_deep", None):
            await self.freeze_pending_state(project_id, session_id)
        # Adaptive retry policy: keep retrying (up to `max_attempts`) as long as each
        # failure is for a DIFFERENT reason — evidence the model is self-correcting on the
        # accumulated error feedback. Stop as soon as the SAME reason recurs: a repeated
        # error means the model is stuck, not progressing, so further re-rolls only waste
        # time. ALL prior errors are fed back each attempt (the error text alone, not the
        # code — the error is the signal that nudges a different approach).
        # `max_attempts` is a parameter: the cloud fallback re-invokes run_task with a cloud
        # model and max_attempts=1 (a single escalated attempt, not another full retry loop).
        # ——— PRODUCTION MODE: native-first ———————————————————————————————————————
        # A node that declares a native has, by construction, one defensible answer — that
        # is the criterion for writing the native at all (approach_docs/019). In a real
        # analysis there is nothing to gain from having the model re-derive it: the model
        # attempt costs tokens and latency, and its FAILED attempts are what corrupt kernel
        # state (rebinding X_test, monkey-patching estimator classes — both observed
        # 2026-08-20). So production runs the native directly and never asks the model.
        #
        # Research mode deliberately does the opposite, because pass@model is undefined if
        # the native runs first — the measurement IS the model's attempt.
        #
        # Judgment nodes that declare no native are model-generated in BOTH modes; this
        # short-circuit only ever applies where an audited implementation already exists.
        if run_mode == "production" and fallback_native and fallback_call and not model_required:
            print(f"    [Executor] ⚙ Production mode: invoking native '{fallback_native}' "
                  f"directly (model attempt skipped).", flush=True)
            _np_result = await self._run_native_fallback(
                fallback_native, fallback_call, project_id, session_id,
                invocation="native_primary")
            if _np_result is not None and _np_result.infeasible:
                return _np_result, self.coder.model   # infeasible: no model attempt either
            if _np_result is not None:
                return _np_result, f"native_primary:{fallback_native}"
            # The native failed. Fall through to the model rather than failing the node —
            # production cares about completing the analysis, and the model is now the
            # backup. This is research mode's ladder, inverted.
            print(f"    [Executor] ⚠ Native '{fallback_native}' failed; falling back to the "
                  f"model for this node.", flush=True)

        if run_mode == "production" and model_required and fallback_native:
            print(f"    [Executor] ✍ Production mode: '{task_description[:40]}...' is a "
                  f"reasoning node (model_required) — the model writes it; "
                  f"'{fallback_native}' stays available only as a rescue.", flush=True)

        retry_count = 0
        model_recoveries = 0  # LM Studio ejections survived in this task (no attempt spent)
        # Bound before the loop: the post-loop fallback block reads these, and a loop that
        # never runs a full iteration (max_attempts exhausted by a caller, or an early exit)
        # would otherwise leave them undefined and raise UnboundLocalError instead of
        # reporting the real failure.
        contract = None
        exec_result = None
        error_feedback = None
        previous_code = ""
        error_history = []           # one human-readable error string per failed attempt
        if prior_feedback:
            # Targeted rerun: why the previous workflow attempt's result was not enough.
            error_history.append(f"(previous workflow attempt) {prior_feedback}")
            error_feedback = render_error_feedback(error_history)
        error_reason_counts = {}     # normalized reason -> count (a reason seen twice => stop)
        last_bad_text = ""           # last unparseable generation, for the failure payload

        # First-attempt prior: recurring structural failures this recipe step has hit in
        # PAST runs (from the cross-run error ledger), injected so the model can preempt
        # known dead ends before it makes them. None if off-recipe or nothing recurs yet.
        pitfalls_prior = common_pitfalls(recipe_id, task_description)
        if pitfalls_prior:
            print(f"    [Executor] Injecting {pitfalls_prior.count(chr(10)) + 1} known "
                  f"pitfall(s) for this recipe step (from error ledger)", flush=True)

        # Buffer for reasoning debouncing
        reasoning_buffer = []
        last_emit = 0.0

        async def debounced_stream_callback(token: str):
            nonlocal last_emit
            if not stream_callback: return
            reasoning_buffer.append(token)
            now = time.time()
            if now - last_emit > 0.15:
                delta = "".join(reasoning_buffer)
                reasoning_buffer.clear()
                last_emit = now
                await stream_callback(delta)

        async def poll_logs_loop():
            if not stdout_callback: return
            offset_out = 0
            offset_err = 0
            accumulated_out = ""
            accumulated_err = ""
            print(f"    [Executor] Starting log poller for session {session_id}", flush=True)
            while True:
                await asyncio.sleep(1.0)
                logs = await self.sandbox.poll_logs(session_id, offset_out, offset_err)
                if logs:
                    new_out = logs.get("stdout", "")
                    new_err = logs.get("stderr", "")
                    offset_out = logs.get("offset_out", offset_out)
                    offset_err = logs.get("offset_err", offset_err)
                    
                    if new_out or new_err:
                        print(f"    [Executor] Polled {len(new_out)} chars of new stdout from {session_id}", flush=True)
                        accumulated_out += new_out
                        accumulated_err += new_err
                        combined = accumulated_out + "\n" + accumulated_err

                        # Collapse tqdm redraws AND drop internal telemetry lines. The
                        # sentinel strip matters here specifically: the insights postamble
                        # and the floor/metrics probes print to this SAME session while
                        # this poller is alive, so without it a user watching a running
                        # node sees raw GADS_*_JSON: spam in the final second.
                        await stdout_callback(clean_stdout(combined))

        while retry_count < max_attempts:
            print(f"    [Executor] --- Step {retry_count + 1} for: {task_description[:30]}... ---", flush=True)
            
            try:
                # 0. Early Exit if Cancelled
                if cancel_check and await cancel_check():
                    print(f"    [Executor] 🛑 Aborting task due to user cancellation.", flush=True)
                    return ExecutionResult(
                        stdout="", stderr="Workflow cancelled by user.", 
                        error={"ename": "Cancelled", "evalue": "User requested abort"},
                        execution_time_ms=0,
                        kernel_state={}
                    ), self.coder.model

                available_files = self.sandbox.list_workspace_files(project_id)
                
                print(f"    [Executor] Calling {self.coder.model} with {len(self.authoritative_state)} variables...", flush=True)
                
                # Fetch postcondition contract for the worker
                contract = None
                task_escalations = 0
                with Session(engine) as session:
                    from gads.core.models import Task as DBTask
                    t_obj = session.get(DBTask, task_id)
                    if t_obj:
                        contract = t_obj.postcondition_json
                        task_escalations = t_obj.escalation_count or 0

                # Label the upcoming Coder generation with its attempt number so
                # first-shot and retried completions are distinguishable in the trace
                # (telemetry plan 010, Phase 1b).
                from gads.core.llm import trace_context
                ctx = trace_context.get()
                if ctx is not None:
                    ctx.update({"attempt": retry_count + 1, "escalation_count": task_escalations})

                coder_res = await asyncio.wait_for(
                    self.coder.run(CoderInput(
                        task_description=task_description,
                        available_files=available_files,
                        file_schemas=self.file_schemas,
                        authoritative_state=self.authoritative_state,
                        previous_code=previous_code,
                        error_feedback=error_feedback,
                        common_pitfalls=(pitfalls_prior if retry_count == 0 else None),
                        skills_context=skills_context,
                        task_id=str(task_id) if task_id else None,
                        postcondition_contract=contract,
                        state_summary=state_summary
                    ), stream_callback=debounced_stream_callback),
                    # Model-aware, mirroring the sandbox timeout below: a 27B local model
                    # generating a heavily-prompted node (skill body + recipe invariants +
                    # kernel state) measured 190-300s on the bakeoff node, so a flat 300s cut
                    # off generations that were still progressing and cost the whole node.
                    # Execution already got the local allowance; generation had been left at
                    # the cloud figure. Raising the ceiling is the right lever here — the
                    # alternative, escalating to cloud, is the anti-pattern this project
                    # exists to avoid.
                    timeout=(600.0 if "local_model" in (self.coder.model_str or "") else 300.0)
                )
                
                # Flush remaining reasoning
                if stream_callback and reasoning_buffer:
                    delta = "".join(reasoning_buffer)
                    reasoning_buffer.clear()
                    await stream_callback(delta)
                
                current_code = _sanitize_code(coder_res.content.code,
                                              kernel_state=self.authoritative_state)

                # Honesty gate: everything that reaches the sandbox must be a program.
                # A reasoning model that never closes its fence leaks deliberation prose,
                # which the sandbox reports as "ValidationError: syntax error at line n" —
                # a diagnosis the model cannot act on, burning every retry. Checking here
                # (after the sanitizer has had its repair pass, so legitimately fixable
                # code is not rejected) routes any non-program into the CodeGenerationError
                # branch with an actionable remedy, and saves a sandbox round-trip.
                try:
                    ast.parse(current_code)
                except SyntaxError as _se:
                    # Report the error the model must actually FIX. When a generation has
                    # both a uniform-indent artifact and a real syntax error, the repair
                    # above is discarded (it only commits a repair that parses), so the
                    # surfaced error is the indent — a harness-fixable formatting artifact.
                    # The model then "fixes" indentation, hits the same message, and the
                    # same-reason guard stops it, with the true defect never mentioned.
                    # Re-check against a best-effort dedent: if that yields a DIFFERENT
                    # error, that residual is the honest diagnosis.
                    _msg, _line = _se.msg, _se.lineno
                    _lines = current_code.split("\n")
                    _dedented = "\n".join(
                        [_lines[0]] + [ln[4:] if ln.startswith("    ") else ln
                                       for ln in _lines[1:]])
                    try:
                        ast.parse(_dedented)
                    except SyntaxError as _se2:
                        if _se2.msg != _se.msg:
                            _msg, _line = _se2.msg, _se2.lineno
                    _err = CodeGenerationError(
                        f"generated text is not valid Python ({_msg} at line {_line})",
                        content_chars=len(current_code),
                    )
                    _err.text = current_code
                    raise _err from None

                # Kernel-poisoning gate: catch a class/instance method reassignment BEFORE it
                # runs, since once it executes the damage outlives the task, the fallback and
                # the replan (see _detect_kernel_poisoning).
                _poison = _detect_kernel_poisoning(current_code)
                if _poison:
                    print(f"    [Executor] 🚫 Rejected monkey-patch: {_poison[:110]}...", flush=True)
                    _err = CodeGenerationError(_poison, content_chars=len(current_code))
                    _err.text = current_code
                    raise _err from None

                # Scope gate (deterministic recipe plans): reject code that does a LATER
                # node's job before it runs. Local models wrote the whole pipeline into the
                # profiling node and died on its late parts (2026-10-02); this turns that
                # into an early, legible failure the model can fix.
                if scope_forbidden:
                    _viol = _scope_violations(current_code, scope_forbidden)
                    _record_scope_guard(retry_count + 1, scope_forbidden, _viol)
                    if _viol:
                        print(f"    [Executor] 🚫 Scope guard: code binds later nodes' variables "
                              f"{sorted(_viol)} — rejected before execution.", flush=True)
                        _err = ScopeViolationError(
                            "this step's code does the work of later steps — it assigns "
                            + ", ".join(f"`{n}` (produced by: {o})" for n, o in _viol.items()),
                            names=sorted(_viol))
                        _err.text = current_code
                        raise _err from None

                # --- PREDICTIVE RUNTIME ORACLE ---
                # 1. Gather Data Dimensions
                n_rows, m_cols = 0, 0
                for var_info in self.authoritative_state.values():
                    if var_info.get("type") == "DataFrame":
                        shape = var_info.get("shape", [0, 0])
                        n_rows = max(n_rows, shape[0])
                        m_cols = max(m_cols, shape[1])
                
                # 2. Estimate
                est_seconds = RuntimeOracle.estimate_runtime(current_code, n_rows, m_cols)
                print(f"    [Oracle] Estimated Runtime: {est_seconds:.1f}s (N={n_rows}, M={m_cols})", flush=True)

                if task_id:
                    with Session(engine) as session:
                        from gads.core.models import Task as DBTask
                        t_obj = session.get(DBTask, task_id)
                        if t_obj: 
                            t_obj.estimated_runtime_s = est_seconds
                            session.add(t_obj)
                            session.commit()

                # 3. Decision Branch (300s limit)
                if est_seconds > 280.0: # 20s buffer
                    print(f"    [Executor] ⚠️ TASK BYPASSED: Likely to exceed safety limit. Generating handover bundle...", flush=True)
                    bundle_file = await self.handover.create_bundle(project_id, current_code, est_seconds)
                    
                    return ExecutionResult(
                        stdout=f"BYPASSED: Task estimated to take {est_seconds/60:.1f} minutes. Handover bundle created: {bundle_file}",
                        stderr="",
                        result=f"HANDOVER_BUNDLE:{bundle_file}",
                        execution_time_ms=0,
                        kernel_state={}
                    ), coder_res.model_used

                # 0.5. Check Cancellation before Sandbox execution
                if cancel_check and await cancel_check():
                    print(f"    [Executor] 🛑 Aborting execution due to user cancellation.", flush=True)
                    return ExecutionResult(
                        stdout="", stderr="Workflow cancelled by user.", 
                        error={"ename": "Cancelled", "evalue": "User requested abort"},
                        execution_time_ms=0,
                        kernel_state={},
                        code=current_code
                    ), self.coder.model

                print(f"    [Executor] Executing code in sandbox...", flush=True)
                wrapped_code = wrap_for_execution(current_code)

                exec_result = None
                poller = asyncio.create_task(poll_logs_loop())
                try:
                    # The sandbox enforces the limit; the client only waits longer than the
                    # sandbox can take. (The cloud client used to give up at 360 s while the
                    # sandbox ran on to 600 s: an abandoned request that hung the next one.)
                    _sandbox_timeout = 600.0 if "local_model" in (self.coder.model_str or "") else 330.0
                    exec_result = await asyncio.wait_for(
                        self.sandbox.execute(wrapped_code, project_id=project_id, session_id=session_id,
                                             timeout=_sandbox_timeout),
                        timeout=client_wait(_sandbox_timeout)
                    )
                    exec_result.code = current_code # Attach ORIGINAL code for persistence
                    exec_result.stdout, _native_spans = _extract_native_spans(exec_result.stdout)
                    _record_native_spans(_native_spans, "model_code")
                    exec_result.stdout, _inf_rec = _infeasibility.extract(exec_result.stdout)
                    exec_result.infeasible = _infeasibility.confirmed(exec_result.error, _inf_rec)
                    
                    # Parse Semantic Insights
                    if "GADS_INSIGHTS_JSON:" in exec_result.stdout:
                        try:
                            parts = exec_result.stdout.split("GADS_INSIGHTS_JSON:")
                            raw_json = parts[1].strip().split("\n")[0]
                            exec_result.semantic_insights = json.loads(raw_json)
                            exec_result.stdout = parts[0] + "\n".join(parts[1].strip().split("\n")[1:])
                        except Exception as e:
                            print(f"    [Executor] Warning: Failed to parse semantic insights: {e}")

                    # The persisted copy is captured separately from the polled live
                    # stream, so it has to be cleaned separately too — otherwise a task
                    # that looked tidy while running explodes back into hundreds of
                    # duplicated progress-bar lines the moment it completes. Done AFTER
                    # the insights parse above, and safe with respect to every other
                    # sentinel parser: the floor / metrics / state-snapshot probes each
                    # read their own separate execute result, never this one.
                    exec_result.stdout = clean_stdout(exec_result.stdout)

                    # --- AUTOMATIC STRUCTURAL TELEMETRY (The 'Verification Floor') ---
                    # Probe kernel for DataFrames and extract deterministic stats
                    structural_probe_code = """
import json as _json
import pandas as _pd
import numpy as _np
_floor = []
for _name, _obj in {**globals(), **locals()}.items():
    if isinstance(_obj, _pd.DataFrame):
        try:
            _floor.append({
                "artifact": _name,
                "insight": f"Structural Floor: {_name} ({_obj.shape[0]}x{_obj.shape[1]})",
                "evidence": f"Columns: {list(_obj.columns)} | Nulls: {_obj.isna().sum().sum()} | Unique Samples: {_json.dumps({c: str(_obj[c].nunique()) for c in _obj.columns[:5]})}",
                "is_floor": True
            })
        except: pass
print("GADS_FLOOR_JSON:" + _json.dumps(_floor))
"""
                    # Only after a successful execution, and as short as the other probes. It
                    # used to run after every attempt with the default 600 s: after a timeout
                    # whose interrupt did not stop the code, it queued behind it and doubled
                    # the step's wait to 20 min (run 5657cd05, KernelExplainer).
                    try:
                        if exec_result.error is not None:
                            raise _SkipProbe()
                        floor_res = await asyncio.wait_for(self.sandbox.execute(
                            structural_probe_code, project_id=project_id, session_id=session_id,
                            timeout=30.0), timeout=client_wait(30.0))
                        if "GADS_FLOOR_JSON:" in floor_res.stdout:
                            raw_floor = floor_res.stdout.split("GADS_FLOOR_JSON:")[1].strip().split("\n")[0]
                            floor_data = json.loads(raw_floor)
                            exec_result.semantic_insights.extend(floor_data)
                    except _SkipProbe:
                        pass
                    except Exception as e:
                        print(f"    [Executor] Warning: Structural probe failed: {e}")

                    # LOG ACTUAL RUNTIME FOR LEARNING
                    # Scan for first estimator to log
                    estimators = RuntimeOracle.analyze_code(current_code)
                    if estimators:
                        RuntimeOracle.log_execution(
                            estimators[0].name, n_rows, m_cols, 
                            estimators[0].params, exec_result.execution_time_ms / 1000.0
                        )
                finally:
                    poller.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await poller
                        
                    # Final flush. The poller samples on a 1s tick and is cancelled the
                    # instant execution returns, so up to a second of trailing output
                    # never reached the live view. Push the authoritative stdout instead
                    # of racing one more poll: it is already complete and already clean,
                    # so the live view ends on exactly the text that gets persisted.
                    if stdout_callback and exec_result is not None and exec_result.stdout:
                        with contextlib.suppress(Exception):
                            await stdout_callback(exec_result.stdout)

                if exec_result.error is None:
                    print(f"    [Executor] ✅ Execution successful.", flush=True)
                    if exec_result.kernel_state:
                        self.authoritative_state.update(exec_result.kernel_state)
                        print(f"    [Executor] Memory updated. Total variables: {len(self.authoritative_state)}", flush=True)

                    # STATE-DRIFT GATE: code that "succeeded" while clobbering an upstream
                    # node's output has not succeeded — it has quietly changed what every
                    # later node and every native fallback will compute on. Treated as a
                    # normal execution failure so the retry loop feeds it back and the model
                    # can fix it, rather than accepting plausible numbers built on the wrong
                    # data (see check_state_drift).
                    _own = list((contract or {}).get("required_variables") or [])
                    _drift = self.check_state_drift(_own)
                    if not _drift and getattr(self, "protected_deep", None):
                        _drift = await self.check_deep_drift(_own, project_id, session_id)
                    if _drift:
                        _msg = ("Contract violation: this step modified variables produced by "
                                "EARLIER steps that it does not declare as its own outputs — "
                                + "; ".join(_drift) +
                                ". Those belong to the upstream step that created them. Do NOT "
                                "reload, re-split or reassign them; read them as they are. If "
                                "you need a different view, bind a NEW name.")
                        print(f"    [Executor] 🚫 State drift: {'; '.join(_drift)}", flush=True)
                        exec_result.error = {"ename": "StateDriftError", "evalue": _msg}
                        self._capture_attempt("state_drift", coder_res.content.code, current_code,
                                              _msg, task_id, task_description, recipe_id)
                    # OUTPUT GATE (recipe nodes): a node that "succeeded" without binding a
                    # variable it declares in `produces` has not done its job. The next node
                    # then dies on a NameError that blames the wrong step (gemma-4-12b,
                    # 2026-10-02: profiling completed without `item_id_col`).
                    elif (contract or {}).get("recipe_node_id") and _own and (
                            _missing := await self._missing_outputs(
                                _own, exec_result.kernel_state, project_id, session_id)):
                        _msg = ("This step finished without creating its declared outputs: "
                                + ", ".join(f"`{n}`" for n in _missing)
                                + ". Bind every one of them as a top-level variable before the step "
                                  "ends; later steps read them by exactly these names.")
                        print(f"    [Executor] 🚫 Missing outputs: {_missing}", flush=True)
                        exec_result.error = {"ename": "MissingOutputsError", "evalue": _msg}
                        self._capture_attempt("missing_outputs", coder_res.content.code, current_code,
                                              _msg, task_id, task_description, recipe_id)
                    # FIGURE GATE (simplified chart mode, approach_docs/046): the step's
                    # deliverable is a data object in a declared shape; a wrong shape gets
                    # the same feedback loop as any other failure.
                    elif (contract or {}).get("figure") and (
                            _fig_err := await self._check_figure(
                                contract["figure"], exec_result, project_id, session_id)):
                        print(f"    [Executor] 🚫 Figure data: {_fig_err}", flush=True)
                        exec_result.error = {"ename": "FigureDataError", "evalue": _fig_err}
                        self._capture_attempt("figure_data", coder_res.content.code, current_code,
                                              _fig_err, task_id, task_description, recipe_id)
                    # COLUMN GATE: a dataframe contract's required_columns, checked here so a
                    # violation is retry feedback. On the server, after run_task, its only
                    # recovery was escalation: on local routing one violation failed the step
                    # on attempt 1 and cost a plan attempt (run 70077397).
                    elif (contract or {}).get("output_type") == "dataframe" and \
                            (contract or {}).get("required_columns") and (
                            _col_err := await self._column_violation(
                                contract, exec_result, coder_res.model_used)):
                        print(f"    [Executor] 🚫 Columns: {_col_err}", flush=True)
                        exec_result.error = {"ename": "ColumnContractError", "evalue": _col_err}
                        self._capture_attempt("column_contract", coder_res.content.code, current_code,
                                              _col_err, task_id, task_description, recipe_id)
                    # METRICS GATE: a step whose contract names required_metrics has not done
                    # its job until each is a numeric top-level scalar (see _missing_metrics).
                    elif (contract or {}).get("required_metrics") and (
                            _miss_m := await self._missing_metrics(
                                contract["required_metrics"], project_id, session_id)):
                        _msg = ("This step finished without binding its required metrics: "
                                + ", ".join(f"`{n}`" for n in _miss_m)
                                + ". Bind each one as a top-level, finite numeric scalar (an int or "
                                  "float, not NaN, a Series, dict or string) before the step ends, "
                                  f"e.g. `{_miss_m[0]} = <the number>`; GADS reads them by exactly "
                                  "these names. A NaN means it was computed on data where it is "
                                  "undefined (e.g. an AUC on a single-class sample): fix the input.")
                        print(f"    [Executor] 🚫 Missing metrics: {_miss_m}", flush=True)
                        exec_result.error = {"ename": "MissingMetricsError", "evalue": _msg}
                        self._capture_attempt("missing_metrics", coder_res.content.code, current_code,
                                              _msg, task_id, task_description, recipe_id)
                    else:
                        # Step succeeded after ≥1 failure → record that its prior errors were
                        # recoverable (distinguishes recurring-but-fixable from hard dead ends).
                        if error_history:
                            record_resolution(recipe_id, recipe_version, task_description,
                                               coder_res.model_used)
                        self._capture_attempt("executed", coder_res.content.code, current_code,
                                              None, task_id, task_description, recipe_id)
                        return exec_result, coder_res.model_used
                # Not `else`: the state-drift and output gates above turn a successful
                # execution into a failure, and it must get the same feedback, ledger entry
                # and same-reason accounting as any other (previously a drift error fell
                # through here unhandled, with no feedback and no attempt counted).
                # INFEASIBLE (approach_docs/045): a native found the request impossible on
                # this data. Retrying cannot change the data, a fallback would hit the same
                # check, and it is not a coding mistake, so: no retry, no fallback, no
                # error-ledger "pitfall". The workflow stops the run and reports it.
                if exec_result.error is not None and exec_result.infeasible:
                    _inf = exec_result.infeasible
                    print(f"    [Executor] ⛔ Infeasible ({_inf.get('code')}, from "
                          f"{_inf.get('source')}): {_infeasibility.headline(_inf)}. "
                          f"Stopping this step without retry or fallback.", flush=True)
                    self._capture_attempt("infeasible", coder_res.content.code, current_code,
                                          f"{_inf.get('code')}: {_infeasibility.headline(_inf)}",
                                          task_id, task_description, recipe_id)
                    return exec_result, coder_res.model_used
                if exec_result.error is not None:
                    ename = exec_result.error.get("ename", "Error")
                    evalue = exec_result.error.get("evalue", "Unknown error")
                    print(f"    [Executor] ❌ Failure: {ename} - {evalue}", flush=True)
                    if ename not in ("StateDriftError", "MissingOutputsError", "FigureDataError",
                                     "MissingMetricsError", "ColumnContractError"):  # captured above
                        self._capture_attempt("exec_error", coder_res.content.code, current_code,
                                              f"{ename}: {evalue}", task_id, task_description, recipe_id)
                    if ename == "KernelRestarted":
                        # The sandbox restarted a kernel whose code ignored the timeout's
                        # interrupt: every variable of the earlier steps is gone, so no retry of
                        # this step can work. Stop here; a replan rebuilds the state (drafted
                        # plans reset the kernel; recipe plans re-run nodes whose outputs are
                        # no longer live).
                        print("    [Executor] 🛑 Kernel restarted after a timeout it ignored; "
                              "earlier steps' variables are lost. Not retrying this step.",
                              flush=True)
                        self.authoritative_state = {}
                        break

                    # The message is shortened first so that the failing line and the fix
                    # below survive the 1200-char cap on the whole entry (_truncate_error_msg
                    # drops the middle).
                    attempt_msg = (f"{ename}: {_truncate_error_msg(evalue, 550)}"
                                   + _failing_line_note(exec_result.error))
                    # A curated remedy (error_ledger._REMEDIES) helps this run's retry too, not
                    # only future runs' first-attempt prior (run 2c1be036, tick labels).
                    if (_fix := remedy_for(ename, evalue)):
                        attempt_msg += f"\n    FIX: {_fix}"

                    # Enrich KeyError feedback with schema hints when columns are missing
                    # from the DataFrame being operated on but exist in a known parquet file.
                    if ename in ("KeyError", "ValueError") and "not in index" in evalue and self.file_schemas:
                        missing_cols = [c.strip().strip("'\"") for c in re.findall(r"['\"]([^'\"]+)['\"]", evalue)]
                        hints = []
                        for fname, schema in self.file_schemas.items():
                            if not isinstance(schema, dict): continue
                            found = [c for c in missing_cols if c in schema]
                            if found:
                                hints.append(f"  - '{fname}' contains columns: {found}")
                        if hints:
                            attempt_msg += (
                                "\n\nHINT: The missing columns exist in separate parquet files. "
                                "You MUST load each parquet file and merge on 'id' before selecting these columns:\n"
                                + "\n".join(hints)
                                + "\nUse: df = df1.merge(df2, on='id').merge(df3, on='id') etc."
                            )
                            print(f"    [Executor] Added schema hints for {len(hints)} parquet file(s)", flush=True)

                    # Record this attempt and rebuild the cumulative feedback: the Coder
                    # sees EVERY prior error (most recent last), so it can avoid all the
                    # dead ends it has already hit, not just the latest one.
                    error_history.append(attempt_msg)
                    error_feedback = render_error_feedback(
                        error_history, output_tail(exec_result.stdout),
                        await self._variable_probe(ename, evalue, exec_result.error,
                                                   project_id, session_id))
                    previous_code = current_code

                    # Persist to the cross-run error ledger (recipe-scoped, structural only)
                    # so this failure informs future first-attempt priors + hardening.
                    record_error(recipe_id, recipe_version, task_description, ename, evalue,
                                 self.coder.model)

                    # Same-reason guard: if this failure reason has now occurred twice, the
                    # model is looping rather than progressing — stop retrying this task.
                    reason = normalize_error_reason(ename, evalue)
                    error_reason_counts[reason] = error_reason_counts.get(reason, 0) + 1
                    if error_reason_counts[reason] >= 2:
                        print(f"    [Executor] 🛑 Same failure reason twice ({ename}) — "
                              f"stopping retries after {retry_count + 1} attempt(s); no progress.", flush=True)
                        break
                    retry_count += 1

            except ScopeViolationError as e:
                print(f"    [Executor] ❌ Scope violation: {e}", flush=True)
                self._capture_attempt("scope_violation", getattr(e, "text", None), None, str(e),
                                      task_id, task_description, recipe_id)
                attempt_msg = (
                    f"ScopeViolation: {e}.\n\n"
                    "REMEDY: Do ONLY what THIS step's instructions ask. Those variables are "
                    "created by later steps, which run after this one — do not fit models, "
                    "build their inputs or compute their metrics here. Delete that code and "
                    "end once this step's own outputs exist."
                )
                error_history.append(attempt_msg)
                error_feedback = render_error_feedback(error_history)
                record_error(recipe_id, recipe_version, task_description,
                             "ScopeViolation", ", ".join(e.names), self.coder.model)
                reason = normalize_error_reason("ScopeViolation", ", ".join(e.names))
                error_reason_counts[reason] = error_reason_counts.get(reason, 0) + 1
                if error_reason_counts[reason] >= 2:
                    print(f"    [Executor] 🛑 Same scope violation twice — stopping retries "
                          f"after {retry_count + 1} attempt(s).", flush=True)
                    exec_result = ExecutionResult(
                        stdout="", stderr=(getattr(e, "text", "") or "")[:8000],
                        error={"ename": "ScopeViolation", "evalue": str(e)},
                        execution_time_ms=0, kernel_state={}
                    )
                    break
                retry_count += 1
                continue

            except LocalModelUnloaded as e:
                # LM Studio ejected the model mid-call. Nothing about this attempt is the
                # model's doing, so it costs no attempt: wait here, OUTSIDE the generation's
                # wait_for (a wait inside it would be cut off and read as a timeout), then
                # redo the same step. The heartbeat loop keeps the task alive meanwhile.
                # await_local_model raises LocalModelUnavailable when it does not come back;
                # that propagates out of run_task and halts the run as void.
                model_recoveries += 1
                if model_recoveries > MAX_LOCAL_MODEL_RECOVERIES:
                    raise LocalModelUnavailable(
                        f"LM Studio ejected local_model {model_recoveries} times during one task") from e
                await await_local_model(reason=f"task {str(task_id)[:8] if task_id else ''}".strip())
                continue

            except CodeGenerationError as e:
                # Nothing ran: the model emitted no parseable program (reasoning models
                # leak deliberation prose when they never open a fence). Returning here
                # would abort the task on a generation hiccup, and feeding the raw prose
                # onward produces a SyntaxError the model cannot act on — so treat it as
                # a normal failed attempt whose feedback carries the actual remedy.
                print(f"    [Executor] ❌ No usable code generated: {e}", flush=True)
                # Keep the offending text visible: without it these failures are
                # undebuggable — nothing reaches the sandbox, so no stdout/stderr and
                # no result_json.code is ever written for the attempt.
                _bad = getattr(e, "text", "") or ""
                if _bad:
                    print(f"    [Executor] ┌ generated text ({len(_bad)} chars), first 500:\n"
                          + "\n".join("    │ " + ln for ln in _bad[:500].splitlines())
                          + "\n    └", flush=True)
                    last_bad_text = _bad
                self._capture_attempt("no_program", _bad or None, None, str(e),
                                      task_id, task_description, recipe_id)
                attempt_msg = (
                    f"CodeGenerationError: {e}\n\n"
                    "REMEDY: Output ONLY a single ```python fenced block containing the "
                    "complete program. Do NOT deliberate in prose, do NOT restate the task, "
                    "and do NOT think step-by-step outside the fence — write the code directly."
                )
                if getattr(e, "truncated", False):
                    attempt_msg += (
                        " Your last generation was cut off at the token budget: keep the "
                        "program short and skip commentary."
                    )
                error_history.append(attempt_msg)
                error_feedback = render_error_feedback(error_history)
                record_error(recipe_id, recipe_version, task_description,
                             "CodeGenerationError", str(e), self.coder.model)
                reason = normalize_error_reason("CodeGenerationError", str(e))
                error_reason_counts[reason] = error_reason_counts.get(reason, 0) + 1
                if error_reason_counts[reason] >= 2:
                    print(f"    [Executor] 🛑 Same failure reason twice (CodeGenerationError) — "
                          f"stopping retries after {retry_count + 1} attempt(s); no progress.", flush=True)
                    exec_result = ExecutionResult(
                        stdout="", stderr=last_bad_text[:8000],
                        error={"ename": "CodeGenerationError", "evalue": str(e)},
                        execution_time_ms=0, kernel_state={}
                    )
                    break
                retry_count += 1
                continue
            except asyncio.TimeoutError:
                # BREAK, don't return: an early return here jumped clean over the native
                # fallback block below, so a node that timed out never got its declared
                # safety net — and on a local model a slow generation is the single most
                # likely way to fail, i.e. exactly the case the fallback exists for.
                # `_run_native_fallback` carries its own timeout and swallows its own
                # errors, so reaching it costs a bounded attempt and nothing else.
                print(f"    [Executor] ❌ Timeout (LLM or sandbox execution)", flush=True)
                exec_result = ExecutionResult(
                    stdout="", stderr="",
                    error={"ename": "TimeoutError", "evalue": "Operation timed out (LLM generation or sandbox execution exceeded limit)"},
                    execution_time_ms=600000,
                    kernel_state={}
                )
                break
            except Exception as e:
                print(f"    [Executor] ❌ Unexpected error: {e}", flush=True)
                import traceback
                traceback.print_exc()
                return ExecutionResult(
                    stdout="", stderr="",
                    error={"ename": "RuntimeError", "evalue": str(e)},
                    execution_time_ms=0,
                    kernel_state={}
                ), self.coder.model

        # NATIVE FALLBACK (opt-in, post-exhaustion): the model ran and exhausted its retries.
        # If this recipe node declares a native safety net, invoke it deterministically in the
        # live kernel — one call, no replan. The model's capability was still MEASURED (it
        # tried first and failed); this only recovers the run. See approach_docs/019.
        if fallback_native and fallback_call and fallback_mode in ("native", "native_then_cloud"):
            # The fallback's whole value is that it is deterministic and audited — but it runs
            # in the LIVE kernel, so it inherits whatever the failed attempts left behind. If
            # an upstream output has been clobbered, running it produces confident, wrong
            # numbers; failing the node is strictly better.
            _own_fb = list((contract or {}).get("required_variables") or [])
            _fb_drift = self.check_state_drift(_own_fb)
            if not _fb_drift and getattr(self, "protected_deep", None):
                _fb_drift = await self.check_deep_drift(_own_fb, project_id, session_id)
            if _fb_drift:
                print(f"    [Executor] 🚫 Refusing native fallback '{fallback_native}': upstream "
                      f"state was modified by the failed attempts ({'; '.join(_fb_drift)}). "
                      f"Computing on it would yield plausible but wrong results.", flush=True)
                return exec_result, self.coder.model
            fb_result = await self._run_native_fallback(
                fallback_native, fallback_call, project_id, session_id)
            if fb_result is not None and fb_result.infeasible:
                # The model never reached the check (8e48d151); the native did. The step's
                # failure is the data's, not the model's: report it as infeasible.
                return fb_result, self.coder.model
            if fb_result is not None:
                if error_history:
                    record_resolution(recipe_id, recipe_version, task_description,
                                      f"native_fallback:{fallback_native}")
                return fb_result, f"native_fallback:{fallback_native}"

        if exec_result is None:
            exec_result = ExecutionResult(
                stdout="", stderr="",
                error={"ename": "NoAttemptError",
                       "evalue": "No execution attempt was made for this task."},
                execution_time_ms=0, kernel_state={})
        return exec_result, self.coder.model

    async def _check_figure(self, figure: Dict[str, Any], exec_result: ExecutionResult,
                            project_id, session_id) -> Optional[str]:
        """Read the simplified chart's data object from the kernel and validate its shape
        (knowledge/figures.py). On success it is stored on `exec_result.figure` and None is
        returned; otherwise the error text the Coder gets back."""
        from gads.knowledge import figures as _figs
        kind, var = figure.get("kind"), figure.get("data")
        try:
            probe = await asyncio.wait_for(self.sandbox.execute(
                _figs.probe_code(var), project_id=project_id, session_id=session_id, timeout=30.0),
                timeout=client_wait(30.0))
            found, value = _figs.parse_probe(probe.stdout)
            ser_err = _figs.probe_error(probe.stdout)
        except Exception as e:  # noqa: BLE001 - a probe failure must not fail the step
            print(f"    [Executor] Warning: figure probe failed ({e}); not checked.", flush=True)
            return None
        if ser_err:
            return (f"`{var}` could not be read as plain data ({ser_err}). Use plain Python "
                    f"lists, dicts, numbers and strings: {_figs.FIGURE_KINDS[kind]['shape']}.")
        if not found or value is None:
            return (f"`{var}` is not bound (or not JSON-serialisable). Bind it as "
                    f"{_figs.FIGURE_KINDS[kind]['shape']}.")
        norm, err = _figs.validate(kind, value)
        if err:
            return (f"`{var}` has the wrong shape: {err}. Expected "
                    f"{_figs.FIGURE_KINDS[kind]['shape']}.")
        # Coverage (recipe `figure.covers`, a kernel expression listing the expected keys):
        # a well-formed summary of 9 of 15 columns passed as complete (run 2c1be036).
        if figure.get("covers"):
            try:
                cprobe = await asyncio.wait_for(self.sandbox.execute(
                    _figs.probe_code(figure["covers"]), project_id=project_id,
                    session_id=session_id, timeout=30.0), timeout=client_wait(30.0))
                cfound, expected = _figs.parse_probe(cprobe.stdout)
            except Exception as e:  # noqa: BLE001 - fail-open: coverage is an extra check
                print(f"    [Executor] Warning: coverage probe failed ({e}); not checked.", flush=True)
                cfound, expected = False, None
            if not isinstance(expected, list):
                print(f"    [Executor] Warning: coverage `{figure['covers']}` did not evaluate to a "
                      f"list; not checked.", flush=True)
            elif cerr := _figs.coverage_error(value, expected):
                return f"`{var}` is incomplete: {cerr}"
        exec_result.figure = {"kind": kind, "data_var": var, "data": norm}
        return None

    async def _run_native_fallback(self, fallback_native, fallback_call, project_id, session_id,
                                   invocation: str = "native_fallback"):
        """Inject one native's source into the live kernel and run its canonical call to
        satisfy a node whose model codegen exhausted retries. Returns a successful
        ExecutionResult, a failed one carrying `.infeasible` when the native found the request
        impossible on this data (approach_docs/045), or None if the native is unavailable / the
        fallback itself errored.
        Best-effort: never raises."""
        try:
            from gads.knowledge.native import NATIVE_SOURCE
        except Exception:
            NATIVE_SOURCE = {}
        if fallback_native not in NATIVE_SOURCE:
            print(f"    [Executor] ⚠ No native source for fallback '{fallback_native}'; "
                  "failing normally.", flush=True)
            return None
        print(f"    [Executor] ⛑ Native fallback: model exhausted retries — invoking "
              f"'{fallback_native}' for this node.", flush=True)
        try:
            from gads.knowledge.native import traced as _traced
        except Exception:
            _traced = lambda src: src
        # The named native plus every registered native it (or the canonical call)
        # references, transitively: a fallback such as gads_recommend_transformations
        # calls gads_profile_dataframe, and injecting the one function alone would
        # NameError in exactly the state the fallback exists for.
        try:
            from gads.knowledge.native import native_closure as _closure
            needed = _closure(fallback_native, fallback_call)
        except Exception:
            needed = [fallback_native]
        fb_preamble = (
            "import warnings as _wfb\n_wfb.filterwarnings('ignore')\n"
            + "\n".join(_traced(NATIVE_SOURCE[n]) for n in needed) + "\n"
            "if '_gads_insights' not in globals(): _gads_insights = []\n"
            "def gads_emit_insight(artifact, insight, evidence=''):\n"
            "    _gads_insights.append({'artifact': artifact, 'insight': insight, 'evidence': evidence})\n"
        )
        fb_postamble = ("\nimport json as _jfb\n"
                        "print('GADS_INSIGHTS_JSON:' + _jfb.dumps(_gads_insights))\n"
                        "_gads_insights = []\n")
        fb_code = fb_preamble + "\n" + fallback_call + "\n" + fb_postamble
        try:
            fb_result = await asyncio.wait_for(
                self.sandbox.execute(fb_code, project_id=project_id, session_id=session_id,
                                     timeout=330.0),
                timeout=client_wait(330.0))
        except Exception as e:
            print(f"    [Executor] ⚠ Native fallback '{fallback_native}' raised: {e}", flush=True)
            return None
        fb_result.code = fallback_call
        fb_result.stdout, _fb_spans = _extract_native_spans(fb_result.stdout)
        _record_native_spans(_fb_spans, invocation)
        fb_result.stdout, _fb_inf = _infeasibility.extract(fb_result.stdout)
        fb_result.infeasible = _infeasibility.confirmed(fb_result.error, _fb_inf)
        if fb_result.error is not None and fb_result.infeasible:
            print(f"    [Executor] ⛔ Native '{fallback_native}' found the request infeasible: "
                  f"{_infeasibility.headline(fb_result.infeasible)}.", flush=True)
            return fb_result
        if fb_result.error is not None:
            print(f"    [Executor] ⚠ Native fallback '{fallback_native}' also failed: "
                  f"{fb_result.error.get('evalue', '')[:120]}", flush=True)
            return None
        if "GADS_INSIGHTS_JSON:" in fb_result.stdout:
            try:
                parts = fb_result.stdout.split("GADS_INSIGHTS_JSON:")
                fb_result.semantic_insights = json.loads(parts[1].strip().split("\n")[0])
                fb_result.stdout = parts[0] + "\n".join(parts[1].strip().split("\n")[1:])
            except Exception:
                pass
        if fb_result.kernel_state:
            self.authoritative_state.update(fb_result.kernel_state)
        print(f"    [Executor] ✅ Native fallback '{fallback_native}' succeeded.", flush=True)
        return fb_result
