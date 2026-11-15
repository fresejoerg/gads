"""Final report Critique (stage 6), approach_docs/040.

The Critique judges the REPORT, not the execution: execution outcomes reach it as established
facts (`run_facts`), and it returns typed findings. The verdict is derived from them (approved =
no blocker), so the model can no longer return "approved" next to a BLOCKER. A rejection is final
for the run (no replan); the findings go to the critique ledger (`core/critique_ledger.py`) for
cross-run aggregation instead of steering the run they judge.
"""
import json
from typing import Any, List, Optional

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

from gads.agents.base import BaseAgent
from gads.core.prompts import prompt_registry

SEVERITIES = ("blocker", "warning", "suggestion")
CATEGORIES = (
    "objective_gap", "unsupported_claim", "numeric_inconsistency", "missing_section_writeup",
    "failure_misreported", "methodology", "redundant_artifact", "presentation", "other",
)
ADDRESSABLE_BY = ("synthesis", "execution", "recipe", "harness", "unknown")


_BLOCKER_SYNONYMS = {"critical", "blocking", "fail", "failed", "failure", "error", "major", "high", "severe", "reject"}
_SUGGESTION_SYNONYMS = {"minor", "low", "info", "nit", "nitpick", "enhancement", "optional", "note"}
_TEXT_KEYS = ("finding", "issue", "description", "text", "message", "problem", "summary", "detail")


def _text_severity(text: str) -> str:
    """Severity of an unstructured finding, from its own words. Errs toward blocker: a
    malformed reply must not approve silently."""
    up = text.upper()
    if "BLOCKER" in up or "CRITICAL" in up:
        return "blocker"
    if up.startswith("SUGGESTION"):
        return "suggestion"
    return "warning"


def _unstructured(text: str, severity: Optional[str] = None) -> dict:
    return {"severity": severity or _text_severity(text), "category": "other",
            "finding": text.strip()[:600], "evidence": "(unstructured Critique output, repaired)"}


def _coerce(value: Any, allowed: tuple, default: str) -> str:
    """Weak models emit near-miss labels ("Blocker", "objective gap", "unsupported-claim").
    Normalize; anything still unknown becomes `default` rather than failing validation."""
    s = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in allowed:
        return s
    for a in allowed:  # "blocker_issue", "objective_gap_found"
        if s.startswith(a):
            return a
    return default


class CritiqueFinding(BaseModel):
    severity: str = Field(description="blocker | warning | suggestion")
    category: str = Field(default="other", description=" | ".join(CATEGORIES))
    section: Optional[str] = Field(default=None, description="ONE step id exactly as listed in RUN FACTS (e.g. train_model), or null.")
    artifact: Optional[str] = Field(default=None, description="Artifact filename the finding concerns, if any.")
    finding: str = Field(description="One sentence: what is wrong with the report.")
    evidence: str = Field(default="", description="What in the report or the evidence shows it.")
    addressable_by: str = Field(default="unknown", description=" | ".join(ADDRESSABLE_BY))

    @field_validator("severity", mode="before")
    @classmethod
    def _sev(cls, v):
        s = str(v or "").strip().lower()
        if s in _BLOCKER_SYNONYMS:
            return "blocker"
        if s in _SUGGESTION_SYNONYMS:
            return "suggestion"
        return _coerce(v, SEVERITIES, "warning")

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        return _coerce(v, CATEGORIES, "other")

    @field_validator("addressable_by", mode="before")
    @classmethod
    def _addr(cls, v):
        return _coerce(v, ADDRESSABLE_BY, "unknown")

    @field_validator("section", "artifact", mode="before")
    @classmethod
    def _ref(cls, v):
        # A reference, not prose: the ledger clusters on it. Models sometimes write a sentence.
        if v is None or not str(v).strip():
            return None
        return str(v).strip().split(",")[0].split(" (")[0].strip()[:80] or None

    @field_validator("evidence", mode="before")
    @classmethod
    def _evidence(cls, v):
        return "" if v is None else str(v)


class CritiqueInput(BaseModel):
    objective: str
    context_artifacts: str  # task log (current attempt) + artifact summaries + sections brief
    synthesis_narrative: str
    synthesis_takeaways: List[str]
    dashboard_html: str  # distilled Markdown preview (core/distiller.py), not HTML
    run_facts: str = ""  # deterministic execution facts, current attempt only


class CritiqueOutput(BaseModel):
    findings: List[CritiqueFinding] = Field(
        default_factory=list,
        description="Every problem found in the report, each with its severity. Empty if none.")
    redundant_artifacts: List[str] = Field(
        default_factory=list,
        description="Filenames of redundant or low-quality plots to remove from the dashboard.")

    @model_validator(mode="before")
    @classmethod
    def _legacy_shape(cls, data):
        """A reply in the old shape ({is_approved, critique_feedback}, no findings) keeps its
        meaning instead of approving by default: a rejection becomes a blocker."""
        if not isinstance(data, dict) or data.get("findings"):
            return data
        fb = str(data.get("critique_feedback") or "").strip()
        approved = data.get("is_approved")
        substantive = fb and not fb.lower().startswith(("looks good", "approved", "no findings", "lgtm"))
        if approved is False:
            data = {**data, "findings": [_unstructured(fb or "Rejected without feedback.", "blocker")]}
        elif substantive:
            data = {**data, "findings": [_unstructured(fb)]}
        return data

    @field_validator("findings", mode="before")
    @classmethod
    def _findings(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            txt = v.strip()
            if not txt:
                return []
            try:
                v = json.loads(txt)
            except (ValueError, TypeError):
                return [_unstructured(txt)]
        if isinstance(v, dict):
            v = [v]
        out = []
        for f in v if isinstance(v, list) else []:
            if isinstance(f, str):
                if f.strip():
                    out.append(_unstructured(f))
                continue
            if not isinstance(f, dict):
                continue
            text = next((str(f[k]) for k in _TEXT_KEYS if str(f.get(k) or "").strip()), "")
            if not text:
                continue  # nothing to say: not a finding
            out.append({**f, "finding": text})
        # Local models repeat a finding verbatim; one copy is enough (the ledger counts runs).
        seen, uniq = set(), []
        for f in out:
            key = (str(f.get("severity")).lower(), " ".join(str(f["finding"]).lower().split()))
            if key not in seen:
                seen.add(key)
                uniq.append(f)
        return uniq

    @field_validator("redundant_artifacts", mode="before")
    @classmethod
    def _redundant(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        return [str(x) for x in v if str(x).strip()]

    # Computed: present in model_dump() (span output, distillation capture, ledger) and absent
    # from the schema the model is asked to fill.
    @computed_field
    @property
    def is_approved(self) -> bool:
        return not any(f.severity == "blocker" for f in self.findings)

    @computed_field
    @property
    def critique_feedback(self) -> str:
        if not self.findings:
            return "No findings."
        order = {s: i for i, s in enumerate(SEVERITIES)}
        lines = []
        for f in sorted(self.findings, key=lambda f: order.get(f.severity, 9)):
            where = f" [{f.section}]" if f.section else ""
            lines.append(f"{f.severity.upper()} ({f.category}){where}: {f.finding}")
        return "\n".join(lines)


class CritiqueAgent(BaseAgent[CritiqueInput, CritiqueOutput]):
    def __init__(self, model: str = "local_model"):
        super().__init__(
            name="Critique",
            model=model,
            system_prompt=prompt_registry.get_prompt("Critique"),
            output_schema=CritiqueOutput
        )

    async def run(self, input_data: CritiqueInput, **kwargs) -> Any:
        user_content = (
            f"USER OBJECTIVE: {input_data.objective}\n\n"
            + (f"RUN FACTS (established by the executor; do not report these as findings):\n"
               f"{input_data.run_facts}\n\n" if input_data.run_facts else "")
            + f"AGENT SYNTHESIS:\nNarrative: {input_data.synthesis_narrative}\n"
            f"Takeaways: {input_data.synthesis_takeaways}\n\n"
            f"TASK OUTPUTS AND RAW ARTIFACTS:\n{input_data.context_artifacts}\n\n"
            f"FINAL DASHBOARD (distilled preview):\n{input_data.dashboard_html}"
        )
        return await super().run(user_content, **kwargs)
