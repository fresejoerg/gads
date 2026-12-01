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
for k in ("GADS_DEPLOYMENT", "GADS_AUTH", "GADS_DISTILL_CAPTURE", "GADS_HOSTED_TRACING"):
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

print("\n" + "=" * 70)
if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("All hosted-guard checks passed.")
