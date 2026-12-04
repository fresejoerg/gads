"""Regression guard for the relational EDA recipe (tabular_eda.relational.standard) — no LLM, no DB.

1. Fallback path end to end: every node's `fallback_call` runs in a fresh namespace that
   holds only what the executor would inject (`native_closure`), on a synthetic three-table
   fixture with the defects of hosted run d9cc90c3 (users / subscriptions / events). Checks
   that every table is kept whole, the 1:N relationships and orphans are found, the text
   format problems are reported, the joined view keeps the grain's row count, and the
   manifest has one entry per file.
2. Scope: no fallback_call binds a variable a later node produces.
3. Routing guard: `label_conflicts` rejects the single-table recipe on relational data and
   accepts the relational one; the coverage oracle returns the relational recipe.
4. Manifest merge: default still overwrites; merge=True keeps the other files.

    PYTHONPATH=src uv run python scripts/test_relational_eda.py [--data DIR]

`--data DIR` additionally runs part 1 on real files in DIR (not committed).
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gads.core.executor import _scope_violations  # noqa: E402
from gads.core.knowledge import KnowledgeRegistry  # noqa: E402
from gads.knowledge.native import NATIVE_SOURCE, native_closure  # noqa: E402

RECIPE_ID = "tabular_eda.relational.standard"
failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


def write_fixture(d):
    rng = np.random.default_rng(0)
    uids = [f"U{1000 + i}" for i in range(60)]
    users = pd.DataFrame({
        "user_id": uids,
        "signup_date": [["2024-06-14", "11/08/2025", "Mar 15, 2025"][i % 3] for i in range(60)],
        "acquisition_channel": rng.choice(["paid_search", "organic", "referral"], 60),
    })
    subs = pd.DataFrame({
        "user_id": [uids[i % 40] for i in range(50)],          # 10 users hold two plans
        "plan_tier": [["Pro ", "pro", "PLUS", " plus", "Team"][i % 5] for i in range(50)],
        "monthly_price": [["$20.00", "200.0", "1,200", "$28"][i % 4] for i in range(50)],
    })
    ev_uids = [uids[i % 60] for i in range(300)] + ["U9999"] * 7   # 7 orphan events
    events = pd.DataFrame({
        "event_id": [f"E{i}" for i in range(307)],
        "user_id": ev_uids,
        "event_date": [["2026-01-05", "01/22/2026", "1770076800"][i % 3] for i in range(307)],
        "messages_sent": [(-1 if i % 25 == 0 else i % 17) for i in range(307)],
        "platform": rng.choice(["web", "ios", "android"], 307),
    })
    users.to_csv(os.path.join(d, "users.csv"), index=False)
    subs.to_csv(os.path.join(d, "subscriptions.csv"), index=False)
    events.to_csv(os.path.join(d, "events.csv"), index=False)
    with open(os.path.join(d, "metrics.json"), "w") as f:      # a GADS file, must be ignored
        f.write("{}")
    return {"users.csv": 60, "subscriptions.csv": 50, "events.csv": 307}


def run_fallbacks(d, recipe, expected_rows=None):
    """Run every node's fallback_call as the executor would, in workspace `d`."""
    ns = {}
    cwd = os.getcwd()
    os.chdir(d)
    try:
        for node in recipe.dag:
            if not node.fallback_call:
                continue
            for name in native_closure(node.fallback_native, node.fallback_call):
                exec(NATIVE_SOURCE[name], ns)
            try:
                exec(node.fallback_call, ns)
                check(f"fallback {node.id} runs", True)
            except Exception as e:  # noqa: BLE001
                check(f"fallback {node.id} runs", False, f"{type(e).__name__}: {e}")
                return ns
            missing = [v for v in node.produces if v not in ns]
            check(f"fallback {node.id} binds its produces", not missing, missing)
    finally:
        os.chdir(cwd)

    tables = ns["tables"]
    if expected_rows:
        check("every data file loaded, GADS files ignored",
              sorted(tables) == sorted(expected_rows), sorted(tables))
        check("no table lost rows",
              all(len(tables[k]) == v for k, v in expected_rows.items()),
              {k: len(t) for k, t in tables.items()})
    rels = ns["relationships"]["relationships"]
    by_child = {(r["parent_table"], r["child_table"]): r for r in rels}
    s = by_child.get(("users.csv", "subscriptions.csv"))
    e = by_child.get(("users.csv", "events.csv"))
    check("users -> subscriptions is 1:N", bool(s) and s["cardinality"] == "1:N", s)
    check("users -> events is 1:N", bool(e) and e["cardinality"] == "1:N", e)
    check("orphan events counted", bool(e) and e["n_child_orphans"] > 0, e)
    check("subscriptions/events reported as N:M siblings",
          any(set(x["tables"]) == {"subscriptions.csv", "events.csv"}
              for x in ns["relationships"]["siblings"]))
    issues = {(i["table"], i["column"], i["issue"]) for i in ns["table_quality"]["format_issues"]}
    for want in [("subscriptions.csv", "monthly_price", "numbers_stored_as_text"),
                 ("subscriptions.csv", "plan_tier", "inconsistent_labels"),
                 ("events.csv", "event_date", "mixed_date_formats"),
                 ("users.csv", "signup_date", "mixed_date_formats"),
                 ("events.csv", "messages_sent", "negative_values")]:
        check(f"format issue found: {want[0]}.{want[1]} {want[2]}", want in issues, sorted(issues))
    check("joined view keeps the grain's rows", ns["join_row_delta"] == 0, ns["join_log"])
    check("grain is events", ns["join_grain"] == "events.csv", ns["join_grain"])
    check("sibling aggregated before join (n_subscriptions present)",
          "n_subscriptions" in ns["joined"].columns, list(ns["joined"].columns))
    check("manifest has one entry per file", ns["n_manifest_files"] == len(tables),
          ns["n_manifest_files"])
    # A failed model attempt can leave `relationships` in any shape (run 456545a4).
    join_node = next(n for n in recipe.dag if n.id == "build_joined_view")
    ns2 = {"tables": tables, "relationships": ["garbled by a failed attempt"]}
    for name in native_closure(join_node.fallback_native, join_node.fallback_call):
        exec(NATIVE_SOURCE[name], ns2)
    try:
        exec(join_node.fallback_call, ns2)
        check("join fallback ignores a garbled `relationships`", ns2["join_row_delta"] == 0)
    except Exception as e:  # noqa: BLE001
        check("join fallback ignores a garbled `relationships`", False, f"{type(e).__name__}: {e}")
    return ns


print("\n1. fallback path on a synthetic three-table fixture")
reg = KnowledgeRegistry("src/gads/knowledge/recipes")
recipe = reg.get_recipe(RECIPE_ID)
check("recipe loads", recipe is not None)
with tempfile.TemporaryDirectory() as d:
    run_fallbacks(d, recipe, write_fixture(d))

if "--data" in sys.argv:
    data_dir = sys.argv[sys.argv.index("--data") + 1]
    print(f"\n1b. fallback path on {data_dir}")
    with tempfile.TemporaryDirectory() as d:
        expected = {}
        for f in os.listdir(data_dir):
            if f.endswith(".csv"):
                df = pd.read_csv(os.path.join(data_dir, f))
                df.to_csv(os.path.join(d, f), index=False)
                expected[f] = len(df)
        ns = run_fallbacks(d, recipe, expected)
        print("    relationships:", [(r["parent_table"], r["child_table"], r["cardinality"],
                                     r["n_child_orphans"]) for r in ns["relationships"]["relationships"]])
        print("    format issues:", [(i["table"], i["column"], i["issue"])
                                     for i in ns["table_quality"]["format_issues"]])
        print("    join log:", ns["join_log"])

print("\n2. scope: no fallback binds a later node's variable")
for i, node in enumerate(recipe.dag):
    later = {v: n.id for n in recipe.dag[i + 1:] for v in n.produces}
    if node.fallback_call:
        v = _scope_violations(node.fallback_call, later)
        check(f"{node.id} fallback stays in scope", not v, v)
produced = [v for n in recipe.dag for v in n.produces]
check("no two nodes produce the same variable", len(produced) == len(set(produced)),
      sorted({v for v in produced if produced.count(v) > 1}))

print("\n3. routing guard")
single = reg.get_recipe("tabular_eda.descriptive.standard")
check("single-table EDA conflicts with relational data",
      bool(reg.label_conflicts(single, "analytics.exploratory", "relational")))
check("relational EDA covers relational data",
      not reg.label_conflicts(recipe, "analytics.exploratory", "relational"))
check("relational EDA conflicts with single-table data",
      bool(reg.label_conflicts(recipe, "analytics.exploratory", "tabular")))
check("unknown labels never conflict", not reg.label_conflicts(single, "unknown", None))
oracle = reg.find_matches({"task_type": "analytics.exploratory", "data_modality": "relational"},
                          "Perform a comprehensive exploratory data analysis on the events, "
                          "subscriptions, and users datasets")
check("oracle returns the relational recipe first", bool(oracle) and oracle[0].id == RECIPE_ID,
      [r.id for r in oracle])
oracle_t = reg.find_matches({"task_type": "analytics.exploratory", "data_modality": "tabular"},
                            "explore this dataset")
check("single-file data still routes to the single-table recipe",
      bool(oracle_t) and oracle_t[0].id == "tabular_eda.descriptive.standard",
      [r.id for r in oracle_t])

rel = KnowledgeRegistry.data_looks_relational
check("users/events/subscriptions look relational", rel({
    "users.csv": ["user_id", "signup_date", "acquisition_channel"],
    "subscriptions.csv": ["user_id", "plan_tier", "monthly_price", "started_at", "ended_at"],
    "events.csv": ["event_id", "user_id", "event_date", "messages_sent", "platform"]}))
check("train/test split is not relational", not rel({
    "train.csv": ["id", "a", "b", "c", "target"], "test.csv": ["id", "a", "b", "c"]}))
check("monthly partitions are not relational", not rel({
    "jan.csv": ["date", "store", "sales"], "feb.csv": ["date", "store", "sales"]}))
check("one file is not relational", not rel({"data.csv": ["a", "b"]}))
check("unrelated files (no shared column) are not relational", not rel({
    "a.csv": ["x", "y"], "b.csv": ["p", "q"]}))

print("\n4. manifest merge")
ns = {}
for name in native_closure("gads_write_transformation_manifest"):
    exec(NATIVE_SOURCE[name], ns)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "m.meta.json")
    a = pd.DataFrame({"x": [1.0, 2.0, None]})
    w = ns["gads_write_transformation_manifest"]
    w({"x": {"impute": "median"}}, df=a, source_file="a.csv", write_path=path)
    w({"x": {"impute": "mean"}}, df=a, source_file="b.csv", write_path=path)
    check("default overwrites (single-table behaviour unchanged)",
          list(json.load(open(path))["files"]) == ["b.csv"])
    w({"x": {"impute": "median"}}, df=a, source_file="a.csv", write_path=path, merge=True)
    check("merge=True keeps the other files",
          sorted(json.load(open(path))["files"]) == ["a.csv", "b.csv"])

print("\n5. gads_parse_dates (general date-representation cases)")
from gads.knowledge.native import NATIVE_REGISTRY, preamble_for_code  # noqa: E402
P = NATIVE_REGISTRY["gads_parse_dates"]
def _d(vals, **kw):
    out, r = P(pd.Series(vals), **kw)
    return [None if pd.isna(x) else x.strftime("%Y-%m-%d %H:%M") for x in out], r
got, r = _d(["2024-03-05", "03/07/2024", "Mar 9, 2024", "20240311", "1710288000", None])
check("mixed representations parse to the right dates",
      got == ["2024-03-05 00:00", "2024-03-07 00:00", "2024-03-09 00:00", "2024-03-11 00:00",
              "2024-03-13 00:00", None], got)
got, r = _d(["31.12.2024", "01.02.2025"])
check("day-first order inferred from evidence", got[1] == "2025-02-01 00:00" and r["day_month_order"] == "day_first", (got, r))
got, r = _d(["01/02/2025", "03/04/2025"])
check("no evidence -> reported ambiguous", r["day_month_order"] == "ambiguous" and r["n_ambiguous_order"] == 2, r)
got, r = _d(["01/02/2025"], dayfirst=True)
check("dayfirst=True honoured when ambiguous", got == ["2025-02-01 00:00"], got)
got, r = _d([1704067200000, 1704067200])
check("epoch ms and s by magnitude", got == ["2024-01-01 00:00", "2024-01-01 00:00"], got)
got, r = _d(["2024-01-01T10:00:00+02:00", "2024-01-01 09:00"])
check("offsets to UTC, naive kept", got == ["2024-01-01 08:00", "2024-01-01 09:00"] and r["n_tz_converted"] == 1, (got, r))
got, r = _d(["n/a", "2024-13-45"])
check("garbage is counted, not guessed", got == [None, None] and r["n_unparseable"] == 2, r)
try:
    pre, _groups = preamble_for_code("x = gads_parse_dates(df['d'])")
    check("model code calling gads_parse_dates gets it injected", "def gads_parse_dates" in pre)
except Exception as e:  # noqa: BLE001
    check("model code calling gads_parse_dates gets it injected", False, e)

print(f"\n{'ALL PASS' if not failures else f'{len(failures)} FAILURE(S): ' + ', '.join(failures)}")
sys.exit(1 if failures else 0)
