"""Regression: which skills a Coder step loads (core/skill_resolution.py).

The Planner can now decide on drafted plans: `skill_mode` auto | only_listed | none next to
its `attached_skills`. Recipe plans are unchanged (the recipe decides; the Planner never runs
on them). Checks every mode, the fallback for a made-up list, that `auto` gives the same
skills the old inline code gave for every recipe step, that the order is stable (the old
code iterated a set, so the order of skills in the prompt changed between processes), the
Planner's whole-word catalogue pruning, and the Planner schema. No LLM, no DB.

    PYTHONPATH=src uv run python scripts/test_skill_resolution.py
"""
import contextlib
import io
import os
import subprocess
import sys

from gads.agents.planner import PlannerTask
from gads.core.knowledge import KnowledgeRegistry
from gads.core.skill_resolution import resolve_task_skills, KEYWORD_HIT_THRESHOLD

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


with contextlib.redirect_stdout(io.StringIO()):
    reg = KnowledgeRegistry("src/gads/knowledge/recipes")
quiet = lambda m: None  # noqa: E731
SHAP_DESC = "Compute SHAP values and rank feature importance for the tuned model"


def resolve(desc, curated, det, mode="auto"):
    return resolve_task_skills(reg, desc, curated, det, mode, log=quiet)


print("1. recipe plans (the recipe decides)")
ids, m = resolve(SHAP_DESC, ["supervised_modeling"], True)
check("curated list + keyword matches with >= 2 hits",
      ids == ["supervised_modeling", "model_explainability", "sandbox_environment"] and m == "auto", ids)
ids, m = resolve(SHAP_DESC, [], True)
check("[] = skill-free: only the sandbox constraints", ids == ["sandbox_environment"] and m == "skill_free", ids)
ids2, _ = resolve(SHAP_DESC, ["supervised_modeling"], True, "none")
check("a skill_mode on a recipe plan is ignored",
      ids2 == ["supervised_modeling", "model_explainability", "sandbox_environment"], ids2)

print("2. drafted plans (the Planner decides)")
ids, m = resolve(SHAP_DESC, ["supervised_modeling"], False, "none")
check("none -> only the sandbox constraints", ids == ["sandbox_environment"] and m == "none", ids)
ids, m = resolve(SHAP_DESC, ["supervised_modeling"], False, "only_listed")
check("only_listed -> exactly the list, no keyword additions",
      ids == ["supervised_modeling", "sandbox_environment"] and m == "only_listed", ids)
ids, m = resolve(SHAP_DESC, ["made_up_skill"], False, "only_listed")
check("only_listed with only made-up ids -> falls back to automatic matching",
      m == "fallback_auto" and "model_explainability" in ids and "made_up_skill" not in ids, (ids, m))
ids, m = resolve(SHAP_DESC, ["supervised_modeling", "made_up_skill"], False, "only_listed")
check("only_listed drops a made-up id but keeps the real ones",
      ids == ["supervised_modeling", "sandbox_environment"] and m == "only_listed", ids)
ids, m = resolve(SHAP_DESC, ["supervised_modeling"], False, "auto")
check("auto -> the list plus keyword matches",
      ids == ["supervised_modeling", "model_explainability", "sandbox_environment"], ids)
ids, m = resolve(SHAP_DESC, [], False, "bogus")
check("an unknown mode is treated as auto", m == "auto" and "model_explainability" in ids, (ids, m))


def old_inline(desc, curated, det):
    """The pre-refactor server.py block, as a set (its order was a set's order)."""
    declared_skill_free = det and isinstance(curated, list) and not curated
    assigned = set(curated or [])
    full = set(assigned)
    if not declared_skill_free:
        for skill, hits in reg.find_skills_scored(desc):
            if skill.id not in full and hits >= KEYWORD_HIT_THRESHOLD:
                full.add(skill.id)
        if not assigned:
            for skill, _ in reg.find_skills_semantic(desc):
                full.add(skill.id)
    full.add("sandbox_environment")
    return {s for s in full if s in reg.skills}


print("3. auto matches the old behaviour on every recipe step")
diffs = []
n = 0
for rid, r in reg.recipes.items():
    for node in r.dag:
        curated = node.attached_skills
        new, _ = resolve(node.intent, curated, True)
        if set(new) != old_inline(node.intent, curated, True):
            diffs.append(f"{rid}:{node.id}")
        n += 1
check(f"same skills for all {n} recipe steps", not diffs, diffs)

print("4. stable order across processes")
code = ("import contextlib,io;from gads.core.knowledge import KnowledgeRegistry;"
        "from gads.core.skill_resolution import resolve_task_skills as r\n"
        "with contextlib.redirect_stdout(io.StringIO()): g=KnowledgeRegistry('src/gads/knowledge/recipes')\n"
        f"print(r(g,{SHAP_DESC + ' with a heatmap visualization and plotting best practices'!r},None,False,log=lambda m:None)[0])")
outs = set()
for seed in ("1", "2", "3"):
    env = {**os.environ, "PYTHONHASHSEED": seed, "GADS_SEMANTIC_SKILLS": "0"}
    outs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                            text=True).stdout.strip().splitlines()[-1])
check("same skill order under different hash seeds", len(outs) == 1, outs)

print("5. Planner")
check("catalogue pruning matches whole words: 'shap' does not match 'shape'",
      KnowledgeRegistry._trigger_hits(["shap"], "reshape the data to a long shape") == 0
      and KnowledgeRegistry._trigger_hits(["shap"], "explain with shap values") == 1)
props = PlannerTask.model_json_schema()["properties"]["skill_mode"]
check("PlannerTask.skill_mode: auto | only_listed | none, default auto",
      props.get("enum") == ["auto", "only_listed", "none"] and props.get("default") == "auto", props)
src = open("src/gads/agents/planner.py").read()
check("the old substring test is gone", "t.lower() in objective_lower" not in src)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All skill-resolution checks passed.")
