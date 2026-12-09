"""Regression guard for the hosted-mode safety switches (approach_docs/032 §0/§2/§8/§9/§10),
no LLM, no network, no DB.

1. Distillation capture: on by default locally, off by default hosted (opt-in only).
2. Tracing: hosted ignores GADS_OTEL_ENDPOINT unless GADS_HOSTED_TRACING=true.
3. Prompt overrides: read locally, ignored hosted.
4. Error ledger: local = the one research ledger, unchanged. Hosted = the curated seed plus
   the run owner's own events; writes only to the owner's file, none outside an owned run;
   one user's errors never reach another user's pitfalls prior.
5. Knowledge / prompt / spec writes: refused hosted for everyone (admin included), allowed
   locally; reads and project routes untouched; every listed route exists in ROUTE_POLICY.
6. require_home_model: hosted refuses local/hybrid launches (and the admin's follow-up lane)
   while LM Studio is unreachable; cloud launches and local deployments never probe.
7. Trace export (approach_docs/044): locally every trace; hosted only registered traces
   (admin's runs, a tester's with opt-in AND GADS_TRACE_TESTERS), fail closed; calls outside
   an exported run carry "no-log" and no traceparent; the MLflow link is admin-only.

    PYTHONPATH=src uv run python scripts/test_hosted_guards.py
"""
import asyncio
import json
import os
import sys
import tempfile
import uuid
from types import SimpleNamespace

sys.path.insert(0, "src")
os.environ.setdefault("GADS_DATABASE_URL", "postgresql://unused/unused")  # import-time guard only
for k in ("GADS_DEPLOYMENT", "GADS_AUTH", "GADS_DISTILL_CAPTURE", "GADS_HOSTED_TRACING",
          "GADS_TRACE_TESTERS", "GADS_MLFLOW_PUBLIC_URL", "GADS_MLFLOW_URL", "GADS_OTEL_ENDPOINT"):
    os.environ.pop(k, None)

from fastapi import HTTPException  # noqa: E402

from gads.core import config, distill_capture, error_ledger, registry, tenancy  # noqa: E402
from gads.core.prompts import FACTORY_DEFAULTS, PromptRegistry  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


def hosted(on: bool):
    if on:
        os.environ["GADS_DEPLOYMENT"] = "hosted"
    else:
        os.environ.pop("GADS_DEPLOYMENT", None)


print("1. distillation capture")
check("local default on", distill_capture.enabled() is True)
os.environ["GADS_DISTILL_CAPTURE"] = "false"
check("local, disabled explicitly", distill_capture.enabled() is False)
hosted(True)
os.environ.pop("GADS_DISTILL_CAPTURE")
check("hosted default OFF", distill_capture.enabled() is False)
os.environ["GADS_DISTILL_CAPTURE"] = "true"
check("hosted, opted in explicitly", distill_capture.enabled() is True)
os.environ.pop("GADS_DISTILL_CAPTURE")
hosted(False)

print("2. tracing")
os.environ["GADS_OTEL_ENDPOINT"] = "http://mlflow:5000/v1/traces"
check("local: endpoint used", config.otel_endpoint() == "http://mlflow:5000/v1/traces")
hosted(True)
check("hosted: endpoint ignored without opt-in", config.otel_endpoint() == "")
os.environ["GADS_HOSTED_TRACING"] = "true"
check("hosted + GADS_HOSTED_TRACING=true: used", config.otel_endpoint() == "http://mlflow:5000/v1/traces")
os.environ.pop("GADS_HOSTED_TRACING")
os.environ.pop("GADS_OTEL_ENDPOINT")
hosted(False)

print("3. prompt overrides")
with tempfile.TemporaryDirectory() as tmp:
    agent = next(iter(FACTORY_DEFAULTS))
    with open(os.path.join(tmp, f"{agent}.md"), "w") as f:
        f.write("LOCAL OVERRIDE")
    check("local: override read", PromptRegistry(tmp).get_prompt(agent) == "LOCAL OVERRIDE")
    hosted(True)
    r = PromptRegistry(tmp)
    check("hosted: factory default, override ignored",
          r.get_prompt(agent) == FACTORY_DEFAULTS[agent] and not r.is_overridden(agent))
    hosted(False)

print("4. error ledger")
with tempfile.TemporaryDirectory() as tmp:
    error_ledger.LEDGER_PATH = os.path.join(tmp, "error_ledger.jsonl")
    error_ledger.SEED_PATH = os.path.join(tmp, "seed.jsonl")
    rid, node = "recipe.x", "Train the model"
    slug = error_ledger.node_slug(node)
    with open(error_ledger.SEED_PATH, "w") as f:
        f.write(json.dumps({"type": "error", "recipe_id": rid, "node": slug, "reason": "KeyError:'seed'",
                            "message": "SEED pitfall", "fix": "seed fix", "count": 3}) + "\n")

    def err(msg):
        error_ledger.record_error(rid, "1", node, "ValueError", msg)

    err("LOCAL value 41"); err("LOCAL value 41")
    p = error_ledger.common_pitfalls(rid, node) or ""
    check("local: writes and reads the research ledger", "LOCAL value 41" in p, p)
    check("local: seed not read", "SEED" not in p, p)

    hosted(True)
    err("NO OWNER secret")
    check("hosted, no run owner: nothing written",
          "NO OWNER" not in open(error_ledger.LEDGER_PATH).read()
          and not os.path.exists(os.path.join(tmp, "error_ledger_users")))
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    with registry.run_settings_scope({}, owner_id=a):
        err("ALICE salary 123456"); err("ALICE salary 123456")
        pa = error_ledger.common_pitfalls(rid, node) or ""
    with registry.run_settings_scope({}, owner_id=b):
        pb = error_ledger.common_pitfalls(rid, node) or ""
    check("hosted: owner sees own errors + the seed", "ALICE" in pa and "SEED" in pa, pa)
    check("hosted: another owner never sees them", "ALICE" not in pb and "SEED" in pb, pb)
    check("hosted: research ledger not read", "LOCAL" not in pa + pb)
    check("hosted: seed count honoured", "(seen 3×) SEED" in pb, pb)
    check("hosted: writes went to the owner's file",
          os.path.exists(os.path.join(tmp, "error_ledger_users", f"{a}.jsonl"))
          and "ALICE" not in open(error_ledger.LEDGER_PATH).read())
    check("owner id cannot escape the directory", error_ledger._user_path("../../etc/passwd").endswith("etcpasswd.jsonl"))
    hosted(False)

print("5. hosted read-only knowledge routes")
admin = tenancy.Caller(id=uuid.uuid4(), email="admin@localhost", role="admin")


def call(method, path):
    route = SimpleNamespace(methods={method}, path=path)
    conn = SimpleNamespace(scope={"route": route, "type": "http", "method": method},
                           path_params={}, state=SimpleNamespace(gads_caller=admin), headers={})
    try:
        tenancy.enforce_route_policy(conn)
        return 200
    except HTTPException as e:
        return e.status_code


check("every read-only route is in ROUTE_POLICY", tenancy.HOSTED_READ_ONLY_ROUTES <= set(tenancy.ROUTE_POLICY),
      tenancy.HOSTED_READ_ONLY_ROUTES - set(tenancy.ROUTE_POLICY))
check("local: admin may save a recipe", call("POST", "/recipes/{filename}") == 200)
os.environ["GADS_DEPLOYMENT"] = "hosted"
for m, pth in sorted(tenancy.HOSTED_READ_ONLY_ROUTES):
    check(f"hosted: {m} {pth} refused for the admin", call(m, pth) == 403)
check("hosted: reading a recipe still allowed", call("GET", "/recipes/{filename}") == 200)
check("hosted: launching a project still allowed", call("POST", "/projects") == 200)
hosted(False)

print("6. require_home_model")
from gads.core import server  # noqa: E402

probes = []


def fake_online(state):
    def f(timeout=2.0):
        probes.append(1)
        return state
    return f


def launch(owner, always_local=False):
    try:
        asyncio.run(server.require_home_model(owner, always_local=always_local))
        return 200
    except HTTPException as e:
        return e.status_code


local_owner = tenancy.Caller(id=uuid.uuid4(), email="admin@localhost", role="admin", settings={"routing_mode": "local"})
cloud_owner = tenancy.Caller(id=uuid.uuid4(), email="admin@localhost", role="admin", settings={"routing_mode": "cloud"})
registry.home_model_online = fake_online(False)
check("local deployment: never blocks, never probes", launch(local_owner) == 200 and not probes)
hosted(True)
check("hosted, local routing, LM Studio offline -> 503", launch(local_owner) == 503)
probes.clear()
check("hosted, cloud routing: no probe", launch(cloud_owner) == 200 and not probes)
check("hosted, admin follow-up lane (always local) offline -> 503", launch(cloud_owner, always_local=True) == 503)
registry.home_model_online = fake_online(True)
check("hosted, local routing, LM Studio online -> allowed", launch(local_owner) == 200)
hosted(False)

print("7. trace export")
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from gads.core import llm, tracing  # noqa: E402

mem = InMemorySpanExporter()
prov = TracerProvider(id_generator=tracing._ProjectTraceIdGenerator())
prov.add_span_processor(tracing._ExportFilter(SimpleSpanProcessor(mem)))
tr = prov.get_tracer("t")


def emit(trace_int):
    tok = tracing._forced_trace_id.set(trace_int)
    try:
        sp = tr.start_span("root", context=tracing.otel_trace.set_span_in_context(tracing.otel_trace.INVALID_SPAN))
    finally:
        tracing._forced_trace_id.reset(tok)
    child = tr.start_span("child", context=tracing.otel_trace.set_span_in_context(sp))
    child.end(); sp.end()
    # a late remote-parent span of the same trace (span_under / record_span path)
    late = tr.start_span("late", context=tracing._remote_parent(format(trace_int, "032x"), format(sp.get_span_context().span_id, "016x")))
    late.end()


def exported_ids():
    ids = {s.context.trace_id for s in mem.get_finished_spans()}
    mem.clear()
    return ids


a, b = uuid.uuid4().int, uuid.uuid4().int
emit(a)
check("local: every trace exported (3 spans)", exported_ids() == {a})
hosted(True)
tracing.allow_export(a)
emit(a); emit(b)
got = exported_ids()
check("hosted: registered trace exported, incl. late remote-parent span", a in got)
check("hosted: unregistered trace NOT exported", b not in got)
tracing.forget_export(a)
emit(a)
check("hosted: after forget_export nothing more of it", exported_ids() == set())

check("run_exports hosted, tracing OFF: admin NOT exported", tracing.run_exports("admin", {}) is False)
os.environ["GADS_OTEL_ENDPOINT"] = "http://mlflow:5000/v1/traces"
check("run_exports hosted, endpoint set but GADS_HOSTED_TRACING unset: admin NOT exported",
      tracing.run_exports("admin", {}) is False)
os.environ["GADS_HOSTED_TRACING"] = "true"
check("run_exports hosted, tracing on: admin yes", tracing.run_exports("admin", {}) is True)
check("run_exports hosted: tester without opt-in no", tracing.run_exports("tester", {}) is False)
check("run_exports hosted: tester opted in but GADS_TRACE_TESTERS unset no",
      tracing.run_exports("tester", {"trace_export": True}) is False)
os.environ["GADS_TRACE_TESTERS"] = "true"
check("run_exports hosted: tester opted in + switch yes", tracing.run_exports("tester", {"trace_export": True}) is True)
check("run_exports hosted: unknown owner no", tracing.run_exports(None, {"trace_export": True}) is False)
os.environ.pop("GADS_TRACE_TESTERS")
os.environ.pop("GADS_HOSTED_TRACING"); os.environ.pop("GADS_OTEL_ENDPOINT")
hosted(False)
check("run_exports local: tester always (local = research DB)", tracing.run_exports("tester", {}) is True)


def prep(ctx, model="claude-haiku-5.5"):
    from gads.core import credentials
    tok = llm.trace_context.set(ctx)
    try:
        with credentials.credentials_scope(credentials.GATEWAY):
            kw = {}
            llm._prepare_llm_kwargs(model, [{"role": "user", "content": "x"}], kw)
        return kw
    finally:
        llm.trace_context.reset(tok)


run_ctx = {"project_id": "p", "trace_id": "0" * 31 + "1", "parent_span_id": "0" * 15 + "2"}
kw = prep({**run_ctx, "export": False})
check("local: traceparent sent, no no-log", "traceparent" in kw.get("extra_headers", {})
      and "no-log" not in kw.get("extra_body", {}))
hosted(True)
kw = prep({**run_ctx, "export": True})
check("hosted exported run: traceparent, no no-log", "traceparent" in kw.get("extra_headers", {})
      and "no-log" not in kw.get("extra_body", {}))
kw = prep({**run_ctx, "export": False})
check("hosted non-exported run: no-log, NO traceparent", kw.get("extra_body", {}).get("no-log") is True
      and "traceparent" not in kw.get("extra_headers", {}))
kw = prep(None)
check("hosted, no run context (follow-up, script): no-log", kw.get("extra_body", {}).get("no-log") is True)
kw = prep({**run_ctx, "export": True, "owner_id": "u1"})
check("owner_id in request metadata", kw["extra_body"]["metadata"].get("owner_id") == "u1")
hosted(False)

check("trace_export is a user setting, bool-normalized",
      registry.validate_settings({"trace_export": 1}, role="tester") == {"trace_export": True})
check("trace_export default off", registry.effective_settings({}, role="tester")["trace_export"] is False)

os.environ["GADS_MLFLOW_URL"] = "http://mlflow:5000"
hosted(True)
check("hosted: no public URL -> no link", config.mlflow_public_url() == "")
os.environ["GADS_MLFLOW_PUBLIC_URL"] = "http://localhost:5000/"
check("hosted: explicit public URL", config.mlflow_public_url() == "http://localhost:5000")
os.environ.pop("GADS_MLFLOW_PUBLIC_URL")
hosted(False)
check("local: public URL falls back to the internal one", config.mlflow_public_url() == "http://mlflow:5000")
os.environ.pop("GADS_MLFLOW_URL")

import inspect  # noqa: E402
from gads.core import server  # noqa: E402
_src = inspect.getsource(server.get_run_trace)
check("get_run_trace drops the MLflow link for non-admins", "is_admin" in _src and '"url"' in _src)

print("\n" + "=" * 70)
if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("All hosted-guard checks passed.")
