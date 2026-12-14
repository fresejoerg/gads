import ast
import httpx
import os
import re
import sys
import time
from typing import List, Optional, Dict, Any, Protocol, runtime_checkable
from pydantic import BaseModel
import uuid

from gads.core import config

class ExecutionResult(BaseModel):
    stdout: str
    stderr: str
    code: Optional[str] = None
    result: Optional[str] = None
    plots: List[str] = []
    displays: List[Dict[str, Any]] = []
    error: Optional[Dict[str, Any]] = None
    execution_time_ms: int
    kernel_state: Dict[str, Any] = {} # New field for state introspection
    semantic_insights: List[Dict[str, Any]] = [] # Insights emitted via gads_emit_insight
    sync_stats: Dict[str, Any] = {}  # workspace sync of this call (isolated backends only)
    infeasible: Optional[Dict[str, Any]] = None  # set by the executor (approach_docs/045)
    figure: Optional[Dict[str, Any]] = None      # simplified chart data, set by the executor (046)
    columns_checked: bool = False  # required_columns verified inside the executor's retry loop

class CodeValidator:
    """Proactively scans code for security and syntax issues."""
    
    # Standard DS libraries are allowed. Block system-level access.
    BLACKLISTED_MODULES = {"subprocess", "shutil", "socket", "requests", "urllib", "pickle", "marshal", "shelve"}

    @staticmethod
    def validate(code: str) -> Optional[str]:
        """
        Returns an error message if code is invalid or dangerous, else None.
        """
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return f"Syntax Error: {e.msg} at line {e.lineno}"

        for node in ast.walk(tree):
            # 1. Security: Block dangerous imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split('.')[0] in CodeValidator.BLACKLISTED_MODULES:
                        return f"Security Error: Import of '{alias.name}' is not allowed."
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split('.')[0] in CodeValidator.BLACKLISTED_MODULES:
                    return f"Security Error: From-Import of '{node.module}' is not allowed."
            
            # 2. Security: Block code-execution primitives. NOTE: getattr/setattr are
            # deliberately allowed — attribute access (e.g. getattr(model, 'coef_')) is
            # idiomatic in sklearn/DS code and blocking it spuriously fails local-model
            # ML tasks. eval/exec/compile remain blocked. 'open' is allowed for DS work.
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in {"eval", "exec", "compile"}:
                        return f"Security Error: Use of '{node.func.id}' is not allowed."
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in {"system", "popen"}:
                        return f"Security Error: Call to dangerous method '{node.func.attr}' is not allowed."

        return None

@runtime_checkable
class SandboxBackend(Protocol):
    """Where task code runs: one IPython kernel per session_id, one workspace per project.

    The seam for remote execution (approach_docs/023 phase 0, 032 phase 0). LocalDockerBackend
    (the MyLocalStack container) is the only implementation today; a remote one (Modal, Docker
    Cloud Sandboxes) implements the same methods. Callers use only these methods, never the
    transport underneath.
    """

    async def execute(self, code: str, project_id: uuid.UUID, session_id: str = "default",
                      workspace_id: Optional[str] = None,
                      timeout: float = 600.0) -> "ExecutionResult": ...

    async def poll_logs(self, session_id: str, offset_out: int = 0,
                        offset_err: int = 0) -> Optional[Dict[str, Any]]: ...

    async def reset_session(self, session_id: str) -> None: ...

    async def health(self) -> None:
        """Raises if the backend is unreachable or unhealthy."""
        ...

    def list_workspace_files(self, project_id: uuid.UUID, subdir_cap: int = 40) -> List[str]: ...

    async def close(self) -> None: ...


def client_wait(sandbox_timeout: float) -> float:
    """How long a caller should wait for `execute(..., timeout=sandbox_timeout)`.

    The sandbox runs one request per kernel at a time: it waits up to `timeout` for a busy
    kernel (then refuses, KernelBusy, without running) and then runs up to `timeout`. So a
    caller must wait for both, plus transport slack, and never give up before the sandbox
    does: an abandoned request that kept running is what hung run 9a12daa2's kernel."""
    return 2.0 * float(sandbox_timeout) + 15.0


class LocalDockerBackend:
    """The MyLocalStack sandbox container, reached over HTTP, with project isolation."""

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or config.sandbox_url()).rstrip("/")
        self.client = httpx.AsyncClient(timeout=720.0) # Must exceed sandbox's 300s execution limit + buffer

    def endpoint(self, key: Optional[str] = None) -> tuple:
        """(base_url, headers) for the sandbox that serves workspace/session `key`.

        One URL + one token here. The seam for per-project remote sandboxes (Modal): a backend
        that runs one sandbox per project overrides this to look up that project's URL and
        token, and every call below goes through it.
        """
        token = config.sandbox_token()
        return self.base_url, ({"Authorization": f"Bearer {token}"} if token else {})

    async def health(self) -> None:
        url, headers = self.endpoint()
        response = await self.client.get(f"{url}/health", headers=headers)
        response.raise_for_status()

    def list_workspace_files(self, project_id: uuid.UUID, subdir_cap: int = 40) -> List[str]:
        """Lists files available in the project's host workspace directory.

        Descends ONE level into subdirectories, so entries appear as `upstream/manifest.json`
        rather than a bare `upstream`. This list is what the Coder is shown as its available
        files: a plain `os.listdir` presented a mounted upstream run (approach_docs/021 §6) as
        one opaque directory name, so the model could not see the artifact it was being asked
        to read and had to trust a path quoted in the recipe intent.

        One level, not full recursion, and capped per directory: the list goes into every
        Coder prompt, and a workspace can hold hundreds of generated files. Directories are
        listed by their contents rather than by name — a bare directory name tells the model
        nothing it can act on.
        """
        host_path = config.workspace_dir(project_id)
        if not os.path.exists(host_path):
            return []
        out: List[str] = []
        for name in sorted(os.listdir(host_path)):
            full = os.path.join(host_path, name)
            if os.path.isdir(full):
                try:
                    children = sorted(c for c in os.listdir(full)
                                      if os.path.isfile(os.path.join(full, c)))
                except OSError:
                    continue
                out.extend(f"{name}/{c}" for c in children[:subdir_cap])
                if len(children) > subdir_cap:
                    out.append(f"{name}/… (+{len(children) - subdir_cap} more)")
            else:
                out.append(name)
        return out

    async def poll_logs(self, session_id: str, offset_out: int = 0, offset_err: int = 0) -> Optional[Dict[str, Any]]:
        """Polls the sandbox for incremental stdout and stderr."""
        try:
            url, headers = self.endpoint(session_id)
            response = await self.client.get(
                f"{url}/sessions/{session_id}/logs",
                params={"offset_out": offset_out, "offset_err": offset_err},
                headers=headers,
                timeout=5.0
            )
            if response.status_code == 200:
                return response.json()
        except Exception:
            pass
        return None

    async def reset_session(self, session_id: str):
        """Forcefully kills the kernel and resets the session in the sandbox container."""
        try:
            url, headers = self.endpoint(session_id)
            await self.client.post(f"{url}/sessions/{session_id}/reset", headers=headers)
        except Exception:
            pass

    async def execute(self, code: str, project_id: uuid.UUID, session_id: str = "default",
                      workspace_id: Optional[str] = None, timeout: float = 600.0) -> ExecutionResult:
        """Validates and executes code in the sandbox, isolated by project."""
        
        # 1. Local AST Validation
        validation_error = CodeValidator.validate(code)
        if validation_error:
            return ExecutionResult(
                stdout="",
                stderr="",
                error={"ename": "ValidationError", "evalue": validation_error, "traceback": []},
                execution_time_ms=0,
                kernel_state={}
            )

        # 2. Remote Execution (Session ID is just the project ID for simple isolation)
        try:
            url, headers = self.endpoint(workspace_id or session_id)
            response = await self.client.post(
                f"{url}/execute",
                headers=headers,
                json={
                    "code": code, 
                    "session_id": session_id,
                    "workspace_id": workspace_id,
                    # Enforced by the sandbox, which also waits at most this long for a
                    # busy kernel and then refuses (KernelBusy) without running. A probe passes
                    # a short one instead of abandoning the request client-side: an abandoned
                    # request kept reading the kernel's output and hung the next one (9a12daa2).
                    "timeout": float(timeout)
                }
            )
            response.raise_for_status()
            return ExecutionResult(**response.json())
        except Exception as e:
            return ExecutionResult(
                stdout="",
                stderr=str(e),
                error={"ename": "ConnectionError", "evalue": f"Failed to reach sandbox: {e}", "traceback": []},
                execution_time_ms=0,
                kernel_state={}
            )

    async def close(self):
        await self.client.aclose()


# Backward-compatible name: scripts and older code construct SandboxClient() directly.
SandboxClient = LocalDockerBackend

def _isolated_http():
    from gads.tools.sandbox_sync import IsolatedHttpBackend
    return IsolatedHttpBackend


def _modal():
    from gads.tools.sandbox_modal import ModalBackend
    return ModalBackend


_BACKENDS = {"local_docker": lambda: LocalDockerBackend, "isolated_http": _isolated_http,
             "modal": _modal}


def _backend_class(name: str):
    try:
        return _BACKENDS[name]()
    except KeyError:
        raise ValueError(f"GADS_SANDBOX_BACKEND={name!r} is not one of {sorted(_BACKENDS)}") from None


# ——— per-project binding (UI sandbox toggle) ——————————————————————————————————————————————
# A project's kernel lives on ONE backend for its whole life: the one its latest workflow launch
# chose (project.sandbox_backend). Every call that names a project follows that binding, so
# flipping the toggle only affects new launches. Unbound projects (pre-toggle rows, scratch
# sessions, test ids with no DB row) use the process's env default, never the toggle.
_PID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_BINDINGS: Dict[str, str] = {}
_BINDINGS_LOADED_AT = 0.0
_BINDINGS_TTL_S = 60.0  # another process (a second backend) may bind; re-read at most this often


def _project_key(key: Optional[str]) -> Optional[str]:
    m = _PID_RE.search(key or "")
    return m.group(0).lower() if m else None


def _load_bindings() -> None:
    """One query for every bound project (cleanup walks ~600 projects; poll_logs runs each second)."""
    global _BINDINGS_LOADED_AT
    _BINDINGS_LOADED_AT = time.monotonic()
    try:
        from sqlalchemy import text
        from sqlmodel import Session
        from gads.core.database import engine
        with Session(engine) as s:
            rows = s.execute(text("SELECT id, sandbox_backend FROM project WHERE sandbox_backend IS NOT NULL")).all()
        _BINDINGS.update({str(pid).lower(): name for pid, name in rows})
    except Exception as e:  # noqa: BLE001  (no DB: scripts, tests; env default applies)
        if not getattr(_load_bindings, "_warned", False):
            print(f"  [Sandbox] project bindings unavailable ({type(e).__name__}); using env default",
                  file=sys.stderr, flush=True)
            _load_bindings._warned = True


def project_backend(project_key: Optional[str]) -> str:
    """The backend a project's calls go to: its binding, else the process's env default."""
    pid = _project_key(project_key)
    if pid is None:
        return config.sandbox_backend()
    if pid not in _BINDINGS and time.monotonic() - _BINDINGS_LOADED_AT > _BINDINGS_TTL_S:
        _load_bindings()
    return _BINDINGS.get(pid) or config.sandbox_backend()


async def bind_project(project_id, name: str) -> None:
    """Bind a project to `name` at workflow launch (before its first sandbox call).

    Moving a project OFF Modal terminates its Modal sandbox, which would otherwise bill for its
    idle timeout. Moving onto a different backend means a fresh kernel either way.
    """
    _backend_class(name)  # validate
    pid = str(project_id).lower()
    prev = project_backend(pid)
    from sqlmodel import Session
    from gads.core.database import engine
    from gads.core.models import Project
    with Session(engine) as s:
        p = s.get(Project, uuid.UUID(pid))
        if p is not None and p.sandbox_backend != name:
            p.sandbox_backend = name
            s.add(p)
            s.commit()
    _BINDINGS[pid] = name
    if prev != name:
        print(f"  [Sandbox] project {pid[:8]} bound to '{name}' (was '{prev}'; fresh kernel)", flush=True)
        if prev == "modal":
            try:
                from gads.tools.sandbox_modal import terminate
                if await terminate(pid):
                    print(f"  [Sandbox] terminated {pid[:8]}'s Modal sandbox", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  [Sandbox] could not terminate {pid[:8]}'s Modal sandbox: {e}", flush=True)


class SandboxRouter:
    """What make_sandbox() returns: routes every call to the backend its PROJECT is bound to.

    Holds one lazily built instance per backend name; callers see the SandboxBackend protocol
    only. A keyless call (health) goes to the current run's backend (its snapshot), else the
    env default.
    """

    def __init__(self, base_url: Optional[str] = None):
        self._base_override = base_url
        self._impls: Dict[str, Any] = {}

    @property
    def base_url(self) -> str:
        """The HTTP sandbox URL this router's local backends use (diagnostics, tests)."""
        return (self._base_override or config.sandbox_url()).rstrip("/")

    def _impl(self, name: str):
        if name not in self._impls:
            cls = _backend_class(name)
            # base_url overrides are meant for the HTTP sandbox; a Modal sandbox has its own URL.
            self._impls[name] = cls(base_url=None if name == "modal" else self._base_override)
        return self._impls[name]

    def backend_for(self, key: Optional[str]):
        return self._impl(project_backend(key))

    async def execute(self, code: str, project_id: uuid.UUID, session_id: str = "default",
                      workspace_id: Optional[str] = None, timeout: float = 600.0) -> "ExecutionResult":
        key = workspace_id or session_id
        if _project_key(key) is None:
            key = str(project_id)
        return await self.backend_for(key).execute(code, project_id, session_id=session_id,
                                                   workspace_id=workspace_id, timeout=timeout)

    async def poll_logs(self, session_id: str, offset_out: int = 0,
                        offset_err: int = 0) -> Optional[Dict[str, Any]]:
        return await self.backend_for(session_id).poll_logs(session_id, offset_out, offset_err)

    async def reset_session(self, session_id: str) -> None:
        return await self.backend_for(session_id).reset_session(session_id)

    async def health(self) -> None:
        name = config.sandbox_backend()
        try:
            from gads.core import registry
            if registry.current_run_settings() is not None:
                name = registry.get_sandbox_backend()
        except Exception:  # noqa: BLE001
            pass
        return await self._impl(name).health()

    def list_workspace_files(self, project_id: uuid.UUID, subdir_cap: int = 40) -> List[str]:
        return self.backend_for(str(project_id)).list_workspace_files(project_id, subdir_cap)

    async def close(self) -> None:
        for impl in self._impls.values():
            await impl.close()


def make_sandbox(base_url: Optional[str] = None) -> SandboxBackend:
    """A FRESH router (its backends own their own HTTP clients), per-project bound."""
    _backend_class(config.sandbox_backend())  # an invalid env default fails here, as before
    return SandboxRouter(base_url=base_url)
