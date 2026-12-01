"""Signals that a run failed for infrastructure reasons, not because of the model.

Dependency-free so offline evaluators (gads.eval) can import it without the app, like
core/stdout_clean.py. Used by core/llm.py (detect an LM Studio ejection), core/server.py
(the halt reason) and eval/rubrics.py (mark such runs void).
"""

# Error texts LM Studio returns once the model is gone ("No models loaded. Please load a
# model ..." for a new request, "Model is unloaded." for one in flight). Ejections seen
# 2026-11-30/12-01 (runs ee6eba66, 50c43a8d, c3eeff17), each burned the rest of the run.
UNLOAD_SIGNS = ("no models loaded", "model is unloaded", "model unloaded", "model has been unloaded")

# Halt reason when local_model did not come back (project.narrative = "[HALTED] " + this + ...).
LOCAL_MODEL_HALT = "Local model unavailable"


def is_local_model_halt(narrative: str) -> bool:
    """A halted run whose cause was the local model going away: the explicit halt reason, or
    (runs before it existed) a fatal error carrying LM Studio's unload text."""
    narr = narrative or ""
    if not narr.startswith("[HALTED]"):
        return False
    return LOCAL_MODEL_HALT in narr or any(s in narr.lower() for s in UNLOAD_SIGNS)
