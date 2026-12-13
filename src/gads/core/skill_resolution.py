"""Which skills a Coder step loads: one function, so the rules can be tested without a run.

Who decides:
- **Recipe plan** (deterministic): the recipe node's `attached_skills`. A non-empty list is
  curated, keyword matches with >= KEYWORD_HIT_THRESHOLD hits are added; `[]` declares the
  node skill-free and suppresses all discovery; no list means nobody curated it (keyword +
  semantic discovery, decided at compile time). The Planner model never runs on these
  plans, so their prompts stay byte-stable for benchmarks.
- **Drafted / advisory plan**: the Planner model. Its `skill_mode` says how far its
  `attached_skills` list is authoritative:
    auto        (default) its list plus keyword matches, plus semantic matches when the
                list is empty. A weak Planner that leaves the field blank still gets the
                safety net; "blank" and "chose none" cannot be told apart from the list.
    only_listed exactly its list. If none of its ids exist (made up), falls back to auto
                and says so: a hallucinated list must not silently strip every skill.
    none        no skills: the step is simple, or the guidance would mislead it.
- `sandbox_environment` is always loaded (the sandbox's hard constraints), in every mode.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

KEYWORD_HIT_THRESHOLD = 2
SKILL_MODES = ("auto", "only_listed", "none")
ALWAYS = "sandbox_environment"


def resolve_task_skills(registry, description: str, curated: Optional[List[str]],
                        plan_is_deterministic: bool, skill_mode: Optional[str] = "auto",
                        log: Callable[[str], None] = print) -> Tuple[List[str], str]:
    """Skill ids for one step, in a stable order, and the mode actually applied
    ("auto" | "only_listed" | "none" | "skill_free" | "fallback_auto")."""
    mode = skill_mode if skill_mode in SKILL_MODES else "auto"
    if plan_is_deterministic:
        mode = "auto"                       # a recipe decides through attached_skills
    ids: List[str] = []

    def add(sid):
        if sid in registry.skills and sid not in ids:
            ids.append(sid)

    if mode == "none":
        log("    [Workflow] Planner chose no skills for this step.")
        applied = "none"
    elif mode == "only_listed":
        for sid in curated or []:
            add(sid)
        if ids:
            log(f"    [Workflow] Planner's skill list is final: {ids}")
            applied = "only_listed"
        else:
            log(f"    [Workflow] Planner asked for only {list(curated or [])}, none of which "
                "exist; falling back to automatic matching.")
            applied = "fallback_auto"
    else:
        applied = "auto"

    if applied in ("auto", "fallback_auto"):
        declared_skill_free = plan_is_deterministic and isinstance(curated, list) and not curated
        if declared_skill_free:
            log("    [Workflow] Node declared skill-free — discovery suppressed.")
            applied = "skill_free"
        else:
            for sid in curated or []:
                add(sid)
            assigned = bool(ids)
            for skill, hits in sorted(registry.find_skills_scored(description),
                                      key=lambda sh: sh[0].id):
                if hits >= KEYWORD_HIT_THRESHOLD:
                    add(skill.id)
            # Semantic discovery only for uncurated steps: curated ones keep byte-stable
            # prompts (frozen benchmarks), uncurated ones get it as a safety net.
            if not assigned:
                for skill, score in registry.find_skills_semantic(description):
                    if skill.id not in ids:
                        add(skill.id)
                        log(f"    [SkillSemantics] attached '{skill.id}' (cos={score:.2f})")
    add(ALWAYS)
    return ids, applied
