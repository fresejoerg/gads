"""Regression guard for hosted trace retention (approach_docs/044 phase C). No LLM, no real MLflow.

Runs against a SCRATCH Postgres database (`gads_retention_test`, wiped each run) and a stub
MLflow server on a random local port.

    docker exec litellm_db psql -U llmuser -d gads -c "create database gads_retention_test"  # once
    PYTHONPATH=src uv run python scripts/test_trace_retention.py

1. Off locally, off with tracing off: sweep and delete_project_traces never call MLflow.
2. plan(): orphans after 24 h, a tester's traces after 30 days, the admin's never, unknown age never.
3. owner_roles(): project id and stage (instruction) id map to the owner's role; ownerless
   project = admin; ids of deleted projects or random ids are orphans.
4. sweep(): paginates the search, sends the time filter, deletes in batches of 100, only the
   planned ids; dry run deletes nothing.
5. delete_project_traces(): project id + instruction ids; MLflow down = fail-open (None).
"""
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_real = os.environ.get("GADS_DATABASE_URL") or dotenv_values(ROOT / ".env").get("GADS_DATABASE_URL", "")
if not _real:
    sys.exit("GADS_DATABASE_URL not found (env or .env)")
os.environ["GADS_DATABASE_URL"] = _real.rsplit("/", 1)[0] + "/gads_retention_test"
for k in ("GADS_DEPLOYMENT", "GADS_HOSTED_TRACING", "GADS_OTEL_ENDPOINT", "GADS_MLFLOW_URL",
          "GADS_MLFLOW_EXPERIMENT_ID", "GADS_TRACE_RETENTION_DAYS", "GADS_TRACE_ORPHAN_HOURS"):
    os.environ.pop(k, None)

from sqlmodel import Session, SQLModel  # noqa: E402

from gads.core import trace_retention as tr  # noqa: E402
from gads.core.database import engine, init_db  # noqa: E402
from gads.core.models import Instruction, Project, User  # noqa: E402

FAILS = []


def check(cond, label, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not cond else ''}")
    if not cond:
        FAILS.append(label)


assert "gads_retention_test" in str(engine.url), engine.url
SQLModel.metadata.drop_all(engine)
init_db()

# ——— stub MLflow ——————————————————————————————————————————————————————————————————————————
STATE = {"traces": [], "searches": [], "deletes": [], "down": False}


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if STATE["down"]:
            self.send_response(503); self.end_headers(); return
        if self.path == "/api/3.0/mlflow/traces/search":
            STATE["searches"].append(body)
            cut = int(body["filter"].split("<")[1])
            items = [t for t in STATE["traces"] if t[1] < cut]
            start = int(body.get("page_token") or 0)
            page = items[start:start + 2]            # tiny pages: pagination is exercised
            out = {"traces": [{"trace_id": t[0], "request_time": time.strftime(
                "%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(t[1] / 1000))} for t in page]}
            if start + 2 < len(items):
                out["next_page_token"] = str(start + 2)
        elif self.path == "/api/2.0/mlflow/traces/delete-traces":
            STATE["deletes"].append(body)
            ids = set(body["request_ids"])
            STATE["traces"] = [t for t in STATE["traces"] if t[0] not in ids]
            out = {"traces_deleted": len(ids)}
        else:
            self.send_response(404); self.end_headers(); return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


srv = HTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=srv.serve_forever, daemon=True).start()
STUB_URL = f"http://127.0.0.1:{srv.server_address[1]}"


def hosted_tracing(on=True):
    if on:
        os.environ.update({"GADS_DEPLOYMENT": "hosted", "GADS_HOSTED_TRACING": "true",
                           "GADS_OTEL_ENDPOINT": STUB_URL + "/v1/traces",
                           "GADS_MLFLOW_EXPERIMENT_ID": "1", "GADS_AUTH": "cf_access"})
    else:
        for k in ("GADS_DEPLOYMENT", "GADS_HOSTED_TRACING", "GADS_OTEL_ENDPOINT",
                  "GADS_MLFLOW_EXPERIMENT_ID", "GADS_AUTH"):
            os.environ.pop(k, None)


HOUR, DAY = 3600_000, 86400_000
NOW = int(time.time() * 1000)

# ——— 1. off switches ——————————————————————————————————————————————————————————————————————
print("1. off unless hosted + tracing")
STATE["traces"] = [("tr-" + uuid.uuid4().hex, NOW - 5 * DAY)]
check(tr.enabled()[0] is False, "local: off")
check("skipped" in tr.sweep() and not STATE["searches"], "local: sweep never calls MLflow")
os.environ.update({"GADS_DEPLOYMENT": "hosted", "GADS_MLFLOW_URL": STUB_URL, "GADS_MLFLOW_EXPERIMENT_ID": "1"})
check(tr.enabled()[0] is False, "hosted, tracing off: off")
check(tr.delete_project_traces(uuid.uuid4(), []) is None and not STATE["deletes"],
      "hosted, tracing off: project delete never calls MLflow")
os.environ.pop("GADS_MLFLOW_URL")
hosted_tracing(False)

# ——— 2. plan ——————————————————————————————————————————————————————————————————————————————
print("2. plan")
a_old, a_new, t_old, t_new, o_old, o_new, unk = (uuid.uuid4() for _ in range(7))
traces = [(tr.trace_id_of(a_old), NOW - 400 * DAY), (tr.trace_id_of(a_new), NOW - DAY),
          (tr.trace_id_of(t_old), NOW - 31 * DAY), (tr.trace_id_of(t_new), NOW - 29 * DAY),
          (tr.trace_id_of(o_old), NOW - 25 * HOUR), (tr.trace_id_of(o_new), NOW - 23 * HOUR),
          (tr.trace_id_of(unk), None), ("tr-not-a-uuid", NOW - 5 * DAY)]
roles = {a_old: "admin", a_new: "admin", t_old: "tester", t_new: "tester", unk: "tester"}
p = tr.plan(traces, roles, NOW)
check(p["orphan"] == [tr.trace_id_of(o_old), "tr-not-a-uuid"], "orphans > 24 h deleted, younger kept", p["orphan"])
check(p["tester_expired"] == [tr.trace_id_of(t_old)], "tester > 30 d deleted, 29 d kept", p["tester_expired"])
check(tr.trace_id_of(a_old) in p["kept"], "admin trace of 400 days kept")
check(tr.trace_id_of(unk) in p["kept"], "unknown age never deleted")
os.environ["GADS_TRACE_RETENTION_DAYS"] = "7"
check(tr.trace_id_of(t_new) in tr.plan(traces, roles, NOW)["tester_expired"], "GADS_TRACE_RETENTION_DAYS honoured")
os.environ.pop("GADS_TRACE_RETENTION_DAYS")

# ——— 3. owner_roles against the database ————————————————————————————————————————————————
print("3. owner_roles")
with Session(engine) as s:
    admin = User(email="admin@t", role="admin"); tester = User(email="tester@t", role="tester")
    s.add(admin); s.add(tester); s.commit(); s.refresh(admin); s.refresh(tester)
    p_admin = Project(name="a", objective="", owner_id=admin.id)
    p_tester = Project(name="t", objective="", owner_id=tester.id)
    p_none = Project(name="n", objective="")
    for x in (p_admin, p_tester, p_none):
        s.add(x)
    s.commit()
    for x in (p_admin, p_tester, p_none):
        s.refresh(x)
    st2 = Instruction(project_id=p_tester.id, content="stage 2", kind="stage", stage_no=2)
    s.add(st2); s.commit(); s.refresh(st2)
    ids = dict(admin=p_admin.id, tester=p_tester.id, none=p_none.id, stage=st2.id)
stray = uuid.uuid4()
r = tr.owner_roles([ids["admin"], ids["tester"], ids["none"], ids["stage"], stray])
check(r.get(ids["admin"]) == "admin", "admin's project -> admin")
check(r.get(ids["tester"]) == "tester", "tester's project -> tester")
check(r.get(ids["none"]) == "admin", "ownerless project -> admin")
check(r.get(ids["stage"]) == "tester", "stage-2 trace (instruction id) -> project owner")
check(stray not in r, "random id -> orphan")

# ——— 4. sweep end to end against the stub ——————————————————————————————————————————————
print("4. sweep")
hosted_tracing(True)
orphans = [("tr-" + uuid.uuid4().hex, NOW - 2 * DAY) for _ in range(205)]   # > 2 delete batches
STATE["traces"] = orphans + [
    (tr.trace_id_of(ids["admin"]), NOW - 90 * DAY), (tr.trace_id_of(ids["tester"]), NOW - 40 * DAY),
    (tr.trace_id_of(ids["stage"]), NOW - 3 * DAY), ("tr-" + uuid.uuid4().hex, NOW - HOUR)]
STATE["searches"].clear(); STATE["deletes"].clear()
dry = tr.sweep(dry_run=True, now_ms=NOW)
check(not STATE["deletes"] and dry["orphan"] == 205 and dry["tester_expired"] == 1,
      "dry run: counts, nothing deleted", {k: v for k, v in dry.items() if k != "would_delete"})
check(len(STATE["searches"]) > 1 and all("trace.timestamp_ms <" in b["filter"] for b in STATE["searches"]),
      "search paginated, with the time filter")
res = tr.sweep(now_ms=NOW)
left = {t[0] for t in STATE["traces"]}
check(res.get("deleted") == 206, "206 deleted (205 orphans + expired tester trace)", res)
check(max(len(d["request_ids"]) for d in STATE["deletes"]) <= 100, "deletes in batches of <= 100")
check(all(d["experiment_id"] == "1" for d in STATE["deletes"]), "only the configured experiment")
check(tr.trace_id_of(ids["admin"]) in left, "admin trace survives")
check(tr.trace_id_of(ids["stage"]) in left, "tester's 3-day-old stage trace survives")
check(len(left) == 3, "young orphan survives too", left)

# ——— 5. project deletion ————————————————————————————————————————————————————————————————
print("5. delete_project_traces")
STATE["deletes"].clear()
n = tr.delete_project_traces(ids["tester"], [ids["stage"]])
sent = STATE["deletes"][0]["request_ids"] if STATE["deletes"] else []
check(sent == [tr.trace_id_of(ids["tester"]), tr.trace_id_of(ids["stage"])], "project + stage trace ids", sent)
STATE["down"] = True
check(tr.delete_project_traces(ids["tester"], []) is None, "MLflow down: fail-open (None)")
try:
    tr.sweep(now_ms=NOW)
    check(False, "sweep raises on MLflow errors (the loop catches and retries)")
except Exception:
    check(True, "sweep raises on MLflow errors (the loop catches and retries)")
STATE["down"] = False
hosted_tracing(False)

srv.shutdown()
print("\n" + "=" * 70)
if FAILS:
    print(f"{len(FAILS)} check(s) FAILED: {FAILS}")
    sys.exit(1)
print("ALL PASS")
