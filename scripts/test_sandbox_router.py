"""Regression guard for the per-project sandbox binding behind the UI toggle. No LLM, no Modal.

Uses the tenancy scratch DB (gads_tenancy_test; create it once, see scripts/test_tenancy.py) and
stub backends that record their calls.

    PYTHONPATH=src uv run python scripts/test_sandbox_router.py

Covers: an unbound project (and a scratch session) uses the process's env default, never the
toggle · every call kind (execute, probe session, poll_logs, reset_session, list files) follows
the project's binding · flipping the toggle after launch does not move a bound project · keyless
health() follows the current run's snapshot · a binding written by another process is picked up
after the cache TTL · rebinding a project off Modal terminates its Modal sandbox · the launch
wrapper binds from the run snapshot BEFORE the workflow's first sandbox call.
"""
import asyncio
import os
import sys
import tempfile
import uuid
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
_real = os.environ.get("GADS_DATABASE_URL") or dotenv_values(ROOT / ".env").get("GADS_DATABASE_URL", "")
if not _real:
    sys.exit("GADS_DATABASE_URL not found (env or .env)")
SCRATCH_URL = _real.rsplit("/", 1)[0] + "/gads_tenancy_test"
assert SCRATCH_URL != _real
TMP = Path(tempfile.mkdtemp(prefix="gads_router_"))
os.environ.update({"GADS_DATABASE_URL": SCRATCH_URL, "GADS_AUTH": "single_user",
                   "GADS_WORKSPACE_ROOT": str(TMP), "GADS_OTEL_ENDPOINT": "",
                   "GADS_SANDBOX_BACKEND": "stub_env", "GADS_SANDBOX_URL": "http://127.0.0.1:9",
                   "GADS_DISTILL_CAPTURE": "false"})

from sqlmodel import Session  # noqa: E402

from gads.core.database import engine, init_db  # noqa: E402
from gads.core.models import Project  # noqa: E402
from gads.core import registry  # noqa: E402
from gads.tools import sandbox as sbx  # noqa: E402
from gads.tools.sandbox import ExecutionResult, make_sandbox, project_backend, bind_project  # noqa: E402

FAILS = []
CALLS = []


def check(cond, label):
    print(f"  {'✓' if cond else '✗'} {label}", flush=True)
    if not cond:
        FAILS.append(label)


def stub(name):
    class Stub:
        def __init__(self, base_url=None):
            pass

        async def execute(self, code, project_id, session_id="default", workspace_id=None, timeout=600.0):
            CALLS.append((name, "execute", session_id))
            return ExecutionResult(stdout=name, stderr="", error=None, execution_time_ms=0, kernel_state={})

        async def poll_logs(self, session_id, offset_out=0, offset_err=0):
            CALLS.append((name, "poll_logs", session_id))

        async def reset_session(self, session_id):
            CALLS.append((name, "reset_session", session_id))

        async def health(self):
            CALLS.append((name, "health", None))

        def list_workspace_files(self, project_id, subdir_cap=40):
            CALLS.append((name, "list", str(project_id)))
            return []

        async def close(self):
            pass
    return lambda: Stub


for n in ("stub_env", "stub_a", "stub_b"):
    sbx._BACKENDS[n] = stub(n)
registry.VALID_SANDBOX_BACKENDS = registry.VALID_SANDBOX_BACKENDS + ("stub_a", "stub_b")

init_db()
with Session(engine) as s:
    projects = [Project(name=f"router-{i}", objective="") for i in range(3)]
    s.add_all(projects)
    s.commit()
    p1, p2, p3 = (str(p.id) for p in projects)


def last():
    return CALLS[-1][0] if CALLS else None


async def main():
    sb = make_sandbox()
    print("1. unbound -> env default, never the toggle")
    registry.set_sandbox_backend("stub_a")              # the toggle says stub_a ...
    await sb.execute("1", project_id=uuid.UUID(p2), session_id=p2)
    check(last() == "stub_env", f"unbound project uses the env default ({last()})")
    await sb.execute("1", project_id=uuid.UUID(p2), session_id="scratch")
    check(last() == "stub_env", "a scratch session (no project key) uses the env default")

    print("2. every call kind follows the binding")
    await bind_project(p1, "stub_b")
    await sb.execute("1", project_id=uuid.UUID(p1), session_id=p1)
    e1 = last()
    await sb.execute("1", project_id=uuid.UUID(p1), session_id=f"probe_{p1}", workspace_id=p1)
    e2 = last()
    await sb.poll_logs(p1); e3 = last()
    await sb.reset_session(p1); e4 = last()
    sb.list_workspace_files(uuid.UUID(p1)); e5 = last()
    check([e1, e2, e3, e4, e5] == ["stub_b"] * 5, f"execute/probe/poll/reset/list -> stub_b ({[e1, e2, e3, e4, e5]})")

    print("3. flipping the toggle does not move a bound project")
    registry.set_sandbox_backend("stub_a")
    await sb.reset_session(p1)
    check(last() == "stub_b", f"bound project stays on stub_b after the toggle flips ({last()})")

    print("4. keyless health follows the run snapshot")
    with registry.run_settings_scope(registry.effective_settings({})):
        await sb.health()
    check(last() == "stub_a", f"health inside a run -> the run's backend ({last()})")
    await sb.health()
    check(last() == "stub_env", f"health outside a run -> env default ({last()})")

    print("5. another process's binding is picked up after the cache TTL")
    with Session(engine) as s:
        p = s.get(Project, uuid.UUID(p3)); p.sandbox_backend = "stub_b"; s.add(p); s.commit()
    sbx._BINDINGS_LOADED_AT = 0.0
    check(project_backend(p3) == "stub_b", "DB binding written elsewhere is read")

    print("6. rebinding off Modal terminates its Modal sandbox")
    import gads.tools.sandbox_modal as sm
    terminated = []

    async def fake_terminate(pid):
        terminated.append(pid)
        return True
    sm.terminate = fake_terminate
    await bind_project(p2, "modal")
    check(terminated == [], "binding onto Modal terminates nothing")
    await bind_project(p2, "stub_a")
    check(terminated == [p2], f"moving off Modal terminated that project's sandbox ({terminated})")

    print("7. the launch wrapper binds from the snapshot before the workflow runs")
    import gads.core.server as server
    seen = {}

    async def fake_workflow(project_id, objective, instruction_id=None):
        seen["binding"] = project_backend(str(project_id))
        seen["snapshot"] = registry.get_sandbox_backend()
    server.run_agent_workflow = fake_workflow
    registry.set_sandbox_backend("stub_b")
    await server.run_agent_workflow_wrapper(uuid.UUID(p2), "x")
    check(seen == {"binding": "stub_b", "snapshot": "stub_b"}, f"bound + snapshot inside the run ({seen})")
    registry.set_sandbox_backend("stub_a")
    await sb.reset_session(p2)
    check(last() == "stub_b", "after the run, a later call (cancel/follow-up) still goes to stub_b")
    with Session(engine) as s:
        check(s.get(Project, uuid.UUID(p2)).sandbox_backend == "stub_b", "binding persisted on the project row")
    await sb.close()

try:
    asyncio.run(main())
finally:
    with Session(engine) as s:
        for pid in (p1, p2, p3):
            p = s.get(Project, uuid.UUID(pid))
            if p:
                s.delete(p)
        s.commit()
print("\nall checks passed" if not FAILS else f"\n{len(FAILS)} check(s) FAILED")
sys.exit(1 if FAILS else 0)
