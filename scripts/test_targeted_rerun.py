"""Regression: a completeness gap on a recipe plan reruns the deficient step (core/targeted_rerun.py).

Run 2c1be036: `bivariate_relationships` completed with n_bivariate_figures = 0; the
CompletenessVerifier flagged it twice, and both replans skipped every node (outputs live in the
kernel), so nothing changed. Covers: postcondition probe (False counts, raising does not),
selection from postconditions and from the gap text, descendants, no-node -> empty, and the real
recipe's DAG. No LLM, no DB, no sandbox.

    PYTHONPATH=src uv run python scripts/test_targeted_rerun.py
"""
import contextlib
import io
import sys

from gads.core import targeted_rerun as tr
from gads.core.knowledge import KnowledgeRegistry

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


with contextlib.redirect_stdout(io.StringIO()):
    reg = KnowledgeRegistry("src/gads/knowledge/recipes")
recipe = reg.recipes["tabular_eda.descriptive.standard"]
dag = tr.dag_view([n.model_dump() for n in recipe.dag])

print("1. postcondition probe")
ns = {"n_bivariate_figures": 0, "eda_summary_text": "ok", "n_univariate_figures": 3}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(tr.postcondition_probe_code(dag), ns)
failed = tr.parse_postcondition_probe(buf.getvalue())
check("False postcondition reported", failed.get("bivariate_relationships") == ["n_bivariate_figures > 0"], failed)
check("true ones not reported", "eda_summary" not in failed and "univariate_distributions" not in failed, failed)
check("a raising postcondition is no evidence", not any("n_tables" in e for v in failed.values() for e in v), failed)
check("probe leaves no globals behind", not [k for k in ns if k.startswith("_gads_pc") or k == "_gpj"],
      [k for k in ns if k.startswith("_g")])

print("2. selection")
gap = ("No bivariate analysis or correlation plots were produced (metrics.json shows "
       "n_bivariate_figures=0.0)")
nodes, fb = tr.select_rerun_nodes(dag, failed, gap)
check("the deficient node is rerun", "bivariate_relationships" in nodes, nodes)
down = {"eda_summary"}   # depends on bivariate_relationships; recommend_transformations does not
check("its descendants are rerun", down <= nodes, (down, nodes))
check("upstream and sibling nodes are not rerun", not ({"profile_dataset", "assess_quality", "recommend_transformations", "univariate_distributions"} & nodes), nodes)
check("the deficient node gets the gap as feedback",
      "n_bivariate_figures > 0" in fb["bivariate_relationships"] and "correlation" in fb["bivariate_relationships"],
      fb.get("bivariate_relationships"))
check("a descendant gets the 'recompute' note", all("upstream step" in fb[n] for n in down), fb)

nodes2, _ = tr.select_rerun_nodes(dag, {}, gap)
check("gap text alone (produced variable named) selects the node", "bivariate_relationships" in nodes2, nodes2)
nodes3, fb3 = tr.select_rerun_nodes(dag, {}, "The report lacks a discussion of fairness.")
check("no node identified -> empty (no replan)", nodes3 == set() and fb3 == {}, nodes3)
nodes4, _ = tr.select_rerun_nodes(dag, {}, "the df was not scaled")
check("short generic names do not match", nodes4 == set(), nodes4)
nodes5, _ = tr.select_rerun_nodes(dag, {"no_such_node": ["x"]}, "")
check("unknown node ids are ignored", nodes5 == set(), nodes5)

print("3. descendants")
toy = {"a": {"depends_on": []}, "b": {"depends_on": ["a"]}, "c": {"depends_on": ["b"]}, "d": {"depends_on": []}}
check("transitive closure", tr.descendants(toy, ["a"]) == {"a", "b", "c"}, tr.descendants(toy, ["a"]))

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All targeted-rerun checks passed.")
