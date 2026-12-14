import asyncio
import json
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from sqlmodel import select, Session
from pydantic import BaseModel as PydanticModel
from gads.core.database import engine
from gads.core.models import Task, OutboxEvent, Project
from gads.core.registry import get_next_model_dynamic
import uuid


class _ColumnVerdict(PydanticModel):
    all_satisfied: bool
    violations: List[str]  # unsatisfied requirement descriptions; empty when all_satisfied


async def _semantic_validate_columns(
    required_cols: List[str],
    actual_cols: List[str],
    model: str,
) -> Optional[str]:
    """
    Asks the LLM to classify whether each required column concept is captured by any
    actual DataFrame column, regardless of exact naming.
    Falls back to substring matching if the LLM call fails.
    Returns an error string on violation, None if all requirements are met.
    """
    from gads.core.llm import get_structured_completion

    requirements_numbered = "\n".join(f"{i+1}. {col}" for i, col in enumerate(required_cols))
    messages = [
        {
            "role": "system",
            "content": (
                "You are a DataFrame schema validator. "
                "Given actual column names and required data concepts, classify each concept "
                "as satisfied or not — a different name is fine if the semantics match "
                "(e.g. 'vader_a' is satisfied by 'vader_score_a'; 'word_len_delta' by 'word_count_delta'). "
                "Respond with JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"ACTUAL COLUMNS: {', '.join(actual_cols)}\n\n"
                f"REQUIRED CONCEPTS:\n{requirements_numbered}\n\n"
                "List any concepts not covered by any actual column in 'violations'. "
                "Set 'all_satisfied' to true only when violations is empty."
            ),
        },
    ]
    try:
        # A reasoning model spends tokens thinking before it answers: with 512 the answer
        # never came (run 70077397, bonsai-27b with a 1024-token reasoning budget, failed
        # every call) and the strict string fallback below decided instead.
        _local = model == "local_model"
        result = await asyncio.wait_for(
            get_structured_completion(
                model=model,
                response_model=_ColumnVerdict,
                messages=messages,
                max_tokens=2048,
            ),
            timeout=180.0 if _local else 35.0,
        )
        if not result.all_satisfied and result.violations:
            return f"Contract Violation: required column concepts not found: {'; '.join(result.violations)}"
        return None
    except Exception as e:
        print(f"    [ExecutionHub] Semantic column validation failed ({e}), falling back to string match.")
        # Fallback: bidirectional substring match (original behaviour)
        for col in required_cols:
            col_l = col.lower()
            if not any(col_l in c.lower() or c.lower() in col_l for c in actual_cols):
                return f"Contract Violation: Column '{col}' not found (string fallback)."
        return None


async def column_violation(contract: Optional[Dict[str, Any]], stdout: str,
                           kernel_state: Optional[Dict[str, Any]],
                           validation_model: str = "local_model") -> Optional[str]:
    """The `required_columns` check of a dataframe contract: an error string, or None.

    Called by the executor inside its retry loop (so a violation is fed back to the model),
    and by validate_contract as the backstop. A required name that is a bound kernel variable
    and no DataFrame's column is a Planner slip (it listed `X_train` as a column, run
    70077397), not a column the step failed to make, so it is skipped."""
    contract = contract or {}
    if contract.get("output_type") != "dataframe":
        return None
    cols = [str(c) for c in (contract.get("required_columns") or [])]
    if not cols:
        return None
    actual_cols: List[str] = []
    for var_info in (kernel_state or {}).values():
        if isinstance(var_info, dict) and var_info.get("type") == "DataFrame":
            actual_cols.extend(str(c) for c in (var_info.get("columns") or []))
    actual_cols = list(dict.fromkeys(actual_cols))
    variables = set((kernel_state or {}).keys())
    cols = [c for c in cols if c in actual_cols or c not in variables]
    if not cols:
        return None
    if actual_cols:
        return await _semantic_validate_columns(cols, actual_cols, validation_model)
    # No DataFrame in the kernel yet: fall back to a stdout substring match
    for col in cols:
        if col.lower() not in (stdout or "").lower():
            return f"Contract Violation: Column '{col}' not found in output."
    return None


class ExecutionHub:
    """Manages task lifecycle, heartbeats, and durable execution."""
    
    def __init__(self, session: Session):
        self.session = session

    def create_outbox_event(self, event_type: str, payload: dict):
        """Creates a transactional outbox event."""
        statement = select(OutboxEvent).order_by(OutboxEvent.sequence.desc()).limit(1)
        last_event = self.session.exec(statement).first()
        next_seq = (last_event.sequence + 1) if last_event else 1
        
        event = OutboxEvent(
            sequence=next_seq,
            type=event_type,
            payload_json=payload
        )
        self.session.add(event)

    async def validate_contract(
        self,
        task: Task,
        stdout: str,
        kernel_state: Optional[Dict[str, Any]] = None,
        semantic_insights: Optional[List[Dict[str, Any]]] = None,
        validation_model: str = "local_model",
        check_columns: bool = True,
    ) -> Optional[str]:
        """
        Validates the sandbox output against the task's postcondition contract.

        Column validation is a semantic classification task: the LLM determines
        whether each required concept is captured by any actual DataFrame column,
        regardless of exact naming.  Falls back to substring matching if the LLM
        call fails.  Insight validation remains a soft-fail (logs warning only).
        """
        if not task.postcondition_json:
            return None

        contract = task.postcondition_json
        ctype = contract.get("output_type")

        try:
            # 1. Column validation — semantic LLM classification. Skipped when the executor
            # already checked it inside its retry loop (ExecutionResult.columns_checked).
            if check_columns:
                violation = await column_violation(contract, stdout, kernel_state, validation_model)
                if violation:
                    return violation

            # 2. Semantic Insight Validation — soft fail (unchanged)
            required_insights = contract.get("required_insights", [])
            if required_insights:
                emitted = [i.get("artifact", "").lower() for i in (semantic_insights or [])]
                emitted += [i.get("insight", "").lower() for i in (semantic_insights or [])]
                for req in required_insights:
                    if not any(req.lower() in e for e in emitted):
                        print(f"    [ExecutionHub] WARNING: Missing required insight '{req}'. Proceeding anyway.")

        except Exception as e:
            return f"Validation Error: {str(e)}"

        return None

    def claim_task(self, task_id: uuid.UUID) -> bool:
        """Atomically claim a task for execution."""
        task = self.session.get(Task, task_id)
        if task and task.status == "pending":
            task.status = "running"
            task.heartbeat = datetime.now()
            self.session.add(task)
            self.create_outbox_event("TASK_STARTED", {"task_id": str(task_id)})
            self.session.commit()
            return True
        return False

    def heartbeat(self, task_id: uuid.UUID):
        """Update the heartbeat for a running task."""
        task = self.session.get(Task, task_id)
        if task and task.status == "running":
            task.heartbeat = datetime.now()
            self.session.add(task)
            self.session.commit()

    def escalate_task(self, task_id: uuid.UUID, error: str, hierarchy: Dict[str, Any]) -> bool:
        """
        Upgrades a task to a more powerful model and re-queues it.
        Uses dynamic selection across tiers with random sampling.
        """
        task = self.session.get(Task, task_id)
        if not task:
            return False
            
        next_model = get_next_model_dynamic(task.assigned_to, hierarchy)
        
        if next_model and task.escalation_count < 2:
            print(f"  [Escalation] Upgrading Task {task_id} from {task.assigned_to} to {next_model} (Tier Shift)")
            
            failure_context = (
                f"\n\n--- PREVIOUS ATTEMPT FAILED ---\n"
                f"Model: {task.assigned_to}\n"
                f"Error: {error}\n"
                f"Note: DO NOT repeat the mistake above.\n"
            )
            
            task.description += failure_context
            task.assigned_to = next_model
            task.escalation_count += 1
            task.status = "pending"
            task.error = f"Escalated: {error}"
            
            self.session.add(task)
            self.create_outbox_event("ESCALATION_STARTED", {
                "task_id": str(task_id),
                "next_model": next_model,
                "error": error
            })
            return True
            
        return False

    def _attach_usage(self, task_id: uuid.UUID, result: Optional[dict]) -> Optional[dict]:
        """Stamp the task's accumulated token/cost usage onto its result.

        Done here rather than at each call site so every terminal path is covered — a node
        that FAILED still spent tokens, and a cost report that silently omits the expensive
        failures is worse than none. Cumulative across the node's retries (core/usage.py).
        """
        try:
            from gads.core import usage as _usage
            snap = _usage.snapshot(task_id)
            if snap:
                result = dict(result or {})
                result["usage"] = snap
        except Exception:
            pass
        return result

    def complete_task(self, task_id: uuid.UUID, result: dict):
        """Mark a task as completed."""
        task = self.session.get(Task, task_id)
        if task:
            result = self._attach_usage(task_id, result)
            task.status = "completed"
            task.result_json = result
            self.session.add(task)
            self.create_outbox_event("TASK_COMPLETED", {"task_id": str(task_id), "result": result})
            self.session.commit()
            # Distillation capture: every ACCEPTED code task, workflow and follow-up alike
            # (core/distill_capture.py). Best-effort; never affects the task.
            if (result or {}).get("code"):
                try:
                    from gads.core.distill_capture import record_accept
                    record_accept(task, result, self.session.get(Project, task.project_id))
                except Exception:
                    pass

    def bypass_task(self, task_id: uuid.UUID, result: dict):
        """Mark a task as bypassed due to complexity."""
        task = self.session.get(Task, task_id)
        if task:
            result = self._attach_usage(task_id, result)
            task.status = "bypassed"
            task.result_json = result
            self.session.add(task)
            self.create_outbox_event("TASK_BYPASSED", {"task_id": str(task_id), "result": result})
            self.session.commit()

    def fail_task(self, task_id: uuid.UUID, error: str, result: Optional[dict] = None):
        """Mark a task as failed."""
        task = self.session.get(Task, task_id)
        if task:
            task.status = "failed"
            task.error = error
            result = self._attach_usage(task_id, result)
            if result:
                task.result_json = result
            self.session.add(task)
            self.create_outbox_event("TASK_FAILED", {"task_id": str(task_id), "error": error})
            self.session.commit()

async def watchdog_loop():
    """Background task to recover orphaned (crashed) tasks."""
    HEARTBEAT_TIMEOUT = timedelta(minutes=5)
    while True:
        with Session(engine) as session:
            timeout_threshold = datetime.now() - HEARTBEAT_TIMEOUT
            statement = select(Task).where(Task.status == "running").where(Task.heartbeat < timeout_threshold)
            orphaned_tasks = session.exec(statement).all()
            for task in orphaned_tasks:
                task.status = "pending"
                task.error = "Orphaned (heartbeat timeout)"
                session.add(task)
            session.commit()
        await asyncio.sleep(60)
